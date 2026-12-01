"""Module 1: User Session Management (Mockup M1, FR1.1-FR1.6).

POST /auth/register   create a Researcher account and sign in          FR1.1
POST /auth/login      sign in with email or username + password        FR1.2
POST /auth/guest      continue as Guest (no account)                   FR1.3
POST /auth/refresh    new access token from a valid refresh token      FR1.6
POST /auth/logout     revoke the refresh token on the server           FR1.4
GET  /auth/me         who am I (role decides which features show)      FR1.5
"""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.deps import get_principal
from app.models import RefreshToken, Role, User
from app.schemas.auth import LoginRequest, RefreshRequest, RegisterRequest, SessionOut, UserOut
from app.security import (DUMMY_HASH, REFRESH, Principal, TokenError, create_access_token,
                          create_guest_token, create_refresh_token, decode_token, hash_password,
                          verify_password)

router = APIRouter(prefix="/auth", tags=["auth"])
settings = get_settings()

_BAD_LOGIN = "Incorrect email/username or password. Please check and try again."
_BAD_REFRESH = "Your session has expired. Please sign in again."


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: datetime) -> datetime:  # SQLite returns naive datetimes
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _issue_session(db: Session, user: User) -> SessionOut:
    refresh, jti, exp = create_refresh_token(user.id)
    db.add(RefreshToken(user_id=user.id, jti=jti, expires_at=exp))
    db.commit()
    return SessionOut(access_token=create_access_token(user.id, user.role), refresh_token=refresh,
                      expires_in=settings.access_token_minutes * 60, role=user.role,
                      user=UserOut.model_validate(user))


@router.post("/register", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, db: Session = Depends(get_db)):
    if db.scalar(select(User.id).where(User.email == body.email)):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            detail="An account with this email already exists. Please sign in instead.")
    if db.scalar(select(User.id).where(func.lower(User.username) == body.username.lower())):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            detail="This username is taken. Please choose another one.")
    user = User(email=body.email, username=body.username, password_hash=hash_password(body.password),
                role=Role.RESEARCHER)
    db.add(user)
    db.commit()
    return _issue_session(db, user)


@router.post("/login", response_model=SessionOut)
def login(body: LoginRequest, db: Session = Depends(get_db)):
    ident = body.identifier.strip()
    cond = (User.email == ident.lower()) if "@" in ident else (func.lower(User.username) == ident.lower())
    user = db.scalar(select(User).where(cond))
    # Always run bcrypt, so unknown accounts and wrong passwords take the same time.
    ok = verify_password(body.password, user.password_hash if user else DUMMY_HASH)
    if not (user and ok):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=_BAD_LOGIN)
    # housekeeping: drop this user's expired refresh tokens
    db.query(RefreshToken).filter(RefreshToken.user_id == user.id,
                                  RefreshToken.expires_at < _now()).delete()
    return _issue_session(db, user)


@router.post("/guest", response_model=SessionOut)
def continue_as_guest():
    token, _ = create_guest_token()
    return SessionOut(access_token=token, expires_in=settings.guest_token_hours * 3600, role=Role.GUEST)


@router.post("/refresh", response_model=SessionOut)
def refresh(body: RefreshRequest, db: Session = Depends(get_db)):
    try:
        claims = decode_token(body.refresh_token, REFRESH)
    except TokenError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=_BAD_REFRESH) from None
    row = db.scalar(select(RefreshToken).where(RefreshToken.jti == claims.get("jti")))
    if row is None or str(row.user_id) != claims.get("sub"):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=_BAD_REFRESH)
    if row.revoked_at is not None:
        # A revoked token was used again: it may have been stolen. End every session of this user.
        db.execute(update(RefreshToken).where(RefreshToken.user_id == row.user_id,
                                              RefreshToken.revoked_at.is_(None)).values(revoked_at=_now()))
        db.commit()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=_BAD_REFRESH)
    if _aware(row.expires_at) <= _now():
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=_BAD_REFRESH)
    user = db.get(User, row.user_id)
    row.revoked_at = _now()  # rotation: each refresh token works exactly once
    return _issue_session(db, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(body: RefreshRequest, db: Session = Depends(get_db)):
    """Always 204, so the response never reveals whether a token was valid."""
    try:
        claims = decode_token(body.refresh_token, REFRESH)
    except TokenError:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    db.execute(update(RefreshToken).where(RefreshToken.jti == claims.get("jti"),
                                          RefreshToken.revoked_at.is_(None)).values(revoked_at=_now()))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me")
def me(p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    if p.is_guest:
        return {"role": Role.GUEST, "user": None}
    return {"role": p.role, "user": UserOut.model_validate(db.get(User, p.user_id))}
