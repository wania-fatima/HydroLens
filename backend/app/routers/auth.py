"""Module 1: User Session Management (Mockup M1, FR1.1-FR1.6).

POST /auth/register   create a Researcher account and sign in          FR1.1, FR1.7
POST /auth/login      sign in with email or username + password        FR1.2, FR1.7
POST /auth/guest      continue as Guest (no account)                   FR1.3
POST /auth/refresh    new access token from the refresh cookie         FR1.6
POST /auth/logout     revoke the refresh token on the server           FR1.4
GET  /auth/me         who am I (role decides which features show)      FR1.5
DELETE /auth/me       delete the account and ALL of its data            FR6.5 (docs/data_retention.md)

Keeping Guest results (FR1.7): when a Guest registers or signs in from the same tab, the frontend sends
the Guest's access token as the Bearer header. Its images and batches are moved into the account, so
they join the history instead of being deleted after 24 hours. Only a valid Guest token can claim, and
only that Guest's own images.

Token handling:
  access token   returned in the JSON body; the frontend keeps it in memory only
  refresh token  set as an httpOnly, SameSite=Strict cookie limited to /api/v1/auth, so page
                 JavaScript can never read it (protects against XSS token theft). Rotated on
                 every use; reuse of an old one ends all of the user's sessions.
"""
from datetime import datetime, timezone

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.responses import JSONResponse
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.deps import get_principal
from pydantic import BaseModel, Field

from app import worker
from app.deps import require_researcher
from app.models import Batch, Image, ImageStatus, RefreshToken, Role, User
from app.ratelimit import FailureLimiter
from app.schemas.auth import LoginRequest, RegisterRequest, SessionOut, UserOut
from app.security import (ACCESS, DUMMY_HASH, REFRESH, Principal, TokenError, create_access_token,
                          create_guest_token, create_refresh_token, decode_token, hash_password,
                          verify_password)

router = APIRouter(prefix="/auth", tags=["auth"])
settings = get_settings()

COOKIE = settings.refresh_cookie_name
COOKIE_PATH = f"{settings.api_prefix}/auth"
_BAD_LOGIN = "Incorrect email/username or password. Please check and try again."
_BAD_REFRESH = "Your session has expired. Please sign in again."

_window, _lockout = settings.login_window_minutes * 60, settings.login_lockout_minutes * 60
account_limiter = FailureLimiter(settings.login_max_failures, _window, _lockout)
ip_limiter = FailureLimiter(settings.login_ip_max_failures, _window, _lockout)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: datetime) -> datetime:  # SQLite returns naive datetimes
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def client_ip(request: Request) -> str:
    """Real client IP. Behind nginx, uvicorn --proxy-headers fills request.client from X-Forwarded-For."""
    return request.client.host if request.client else "unknown"


def _set_refresh_cookie(response: Response, token: str) -> None:
    response.set_cookie(COOKIE, token, max_age=settings.refresh_token_days * 86400, httponly=True,
                        secure=settings.cookie_secure, samesite="strict", path=COOKIE_PATH)


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(COOKIE, path=COOKIE_PATH, httponly=True, secure=settings.cookie_secure,
                           samesite="strict")


_optional_bearer = HTTPBearer(auto_error=False)


def claim_guest_data(db: Session, user: User, creds: HTTPAuthorizationCredentials | None) -> int:
    """Move the calling Guest's images and batches into `user` (FR1.7). Returns the number of images.
    Anything that is not a valid Guest token (none, expired, a Researcher token) claims nothing."""
    if creds is None:
        return 0
    try:
        sub = decode_token(creds.credentials, ACCESS).get("sub", "")
    except TokenError:
        return 0
    if not sub.startswith("guest:"):
        return 0
    guest_id = sub.removeprefix("guest:")
    n = db.query(Image).filter(Image.guest_id == guest_id, Image.user_id.is_(None)).update(
        {Image.user_id: user.id, Image.guest_id: None}, synchronize_session=False)
    db.query(Batch).filter(Batch.guest_id == guest_id, Batch.user_id.is_(None)).update(
        {Batch.user_id: user.id, Batch.guest_id: None}, synchronize_session=False)
    if n:
        worker.log.info("Guest images claimed: %d image(s) moved to user_id=%s", n, user.id)  # REL-4
    return n


def _issue_session(db: Session, user: User, response: Response, claimed: int = 0) -> SessionOut:
    refresh, jti, exp = create_refresh_token(user.id)
    db.add(RefreshToken(user_id=user.id, jti=jti, expires_at=exp))
    db.commit()
    _set_refresh_cookie(response, refresh)
    return SessionOut(access_token=create_access_token(user.id, user.role),
                      expires_in=settings.access_token_minutes * 60, role=user.role,
                      user=UserOut.model_validate(user), claimed_images=claimed)


def _too_many(seconds: int) -> HTTPException:
    minutes = max(1, round(seconds / 60))
    return HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS,
        detail=f"Too many failed sign-in attempts. Please wait {minutes} minute{'s' if minutes > 1 else ''} "
               "and try again.",
        headers={"Retry-After": str(seconds)},
    )


@router.post("/register", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, response: Response, db: Session = Depends(get_db),
             guest: HTTPAuthorizationCredentials | None = Depends(_optional_bearer)):
    if db.scalar(select(User.id).where(User.email == body.email)):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            detail="An account with this email already exists. Please sign in instead.")
    if db.scalar(select(User.id).where(func.lower(User.username) == body.username.lower())):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            detail="This username is taken. Please choose another one.")
    user = User(email=body.email, username=body.username, password_hash=hash_password(body.password),
                role=Role.RESEARCHER)
    db.add(user)
    db.flush()
    claimed = claim_guest_data(db, user, guest)
    db.commit()
    return _issue_session(db, user, response, claimed)


@router.post("/login", response_model=SessionOut)
def login(body: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db),
          guest: HTTPAuthorizationCredentials | None = Depends(_optional_bearer)):
    ident = body.identifier.strip().lower()
    acct_key, ip_key = f"acct:{ident}", f"ip:{client_ip(request)}"
    wait = max(account_limiter.retry_after(acct_key), ip_limiter.retry_after(ip_key))
    if wait:
        raise _too_many(wait)

    cond = (User.email == ident) if "@" in ident else (func.lower(User.username) == ident)
    user = db.scalar(select(User).where(cond))
    # Always run bcrypt, so unknown accounts and wrong passwords take the same time.
    ok = verify_password(body.password, user.password_hash if user else DUMMY_HASH)
    if not (user and ok):
        account_limiter.fail(acct_key)
        ip_limiter.fail(ip_key)
        wait = max(account_limiter.retry_after(acct_key), ip_limiter.retry_after(ip_key))
        if wait:  # this attempt was the one that triggered the lock
            raise _too_many(wait)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=_BAD_LOGIN)

    account_limiter.reset(acct_key)
    db.query(RefreshToken).filter(RefreshToken.user_id == user.id,
                                  RefreshToken.expires_at < _now()).delete()  # housekeeping
    return _issue_session(db, user, response, claim_guest_data(db, user, guest))


@router.post("/guest", response_model=SessionOut)
def continue_as_guest():
    token, _ = create_guest_token()
    return SessionOut(access_token=token, expires_in=settings.guest_token_hours * 3600, role=Role.GUEST)


@router.post("/refresh", response_model=SessionOut, responses={401: {"description": "Session expired"}})
def refresh(response: Response, db: Session = Depends(get_db),
            refresh_token: str | None = Cookie(default=None, alias=COOKIE)):
    def reject() -> JSONResponse:
        """401 that also deletes the dead cookie (a raised HTTPException would drop cookie changes)."""
        r = JSONResponse({"detail": _BAD_REFRESH}, status_code=status.HTTP_401_UNAUTHORIZED)
        _clear_refresh_cookie(r)
        return r

    if not refresh_token:
        return reject()
    try:
        claims = decode_token(refresh_token, REFRESH)
    except TokenError:
        return reject()
    row = db.scalar(select(RefreshToken).where(RefreshToken.jti == claims.get("jti")))
    if row is None or str(row.user_id) != claims.get("sub"):
        return reject()
    if row.revoked_at is not None:
        # A revoked token was used again: it may have been stolen. End every session of this user.
        db.execute(update(RefreshToken).where(RefreshToken.user_id == row.user_id,
                                              RefreshToken.revoked_at.is_(None)).values(revoked_at=_now()))
        db.commit()
        return reject()
    if _aware(row.expires_at) <= _now():
        return reject()
    user = db.get(User, row.user_id)
    row.revoked_at = _now()  # rotation: each refresh token works exactly once
    return _issue_session(db, user, response)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(response: Response, db: Session = Depends(get_db),
           refresh_token: str | None = Cookie(default=None, alias=COOKIE)):
    """Always 204, so the response never reveals whether a token was valid."""
    response.status_code = status.HTTP_204_NO_CONTENT
    _clear_refresh_cookie(response)
    if refresh_token:
        try:
            jti = decode_token(refresh_token, REFRESH).get("jti")
        except TokenError:
            return response
        db.execute(update(RefreshToken).where(RefreshToken.jti == jti, RefreshToken.revoked_at.is_(None))
                   .values(revoked_at=_now()))
        db.commit()
    return response


class DeleteAccountRequest(BaseModel):
    password: str = Field(min_length=1, max_length=128)


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(body: DeleteAccountRequest, response: Response, p: Principal = Depends(require_researcher),
                   db: Session = Depends(get_db)):
    """Delete the Researcher's account, every image, result, file, batch and session. Needs the password
    again, so an unattended signed-in browser cannot do it; wrong guesses count toward the lockout."""
    key = f"delete:{p.user_id}"
    wait = account_limiter.retry_after(key)
    if wait:
        raise _too_many(wait)
    user = db.get(User, p.user_id)
    if not verify_password(body.password, user.password_hash):
        account_limiter.fail(key)
        # 403, not 401: the session is fine, only the confirmation was wrong
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Incorrect password. Your account was not deleted.")
    account_limiter.reset(key)
    busy = db.scalar(select(func.count()).select_from(Image).where(
        Image.user_id == user.id, Image.status.in_([ImageStatus.QUEUED, ImageStatus.PROCESSING])))
    if busy:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            detail=f"{busy} of your images are still being processed. Please wait until they "
                                   "finish, then delete your account.")
    images = db.scalars(select(Image).where(Image.user_id == user.id)).all()
    for img in images:
        worker.delete_image(db, img)
    db.flush()
    db.query(Batch).filter(Batch.user_id == user.id).delete()
    db.query(RefreshToken).filter(RefreshToken.user_id == user.id).delete()
    db.delete(user)
    db.commit()
    worker.log.info("Account deleted: user_id=%s with %d image(s)", p.user_id, len(images))  # REL-4
    response.status_code = status.HTTP_204_NO_CONTENT
    _clear_refresh_cookie(response)
    return response


@router.get("/me")
def me(p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    if p.is_guest:
        return {"role": Role.GUEST, "user": None}
    return {"role": p.role, "user": UserOut.model_validate(db.get(User, p.user_id))}
