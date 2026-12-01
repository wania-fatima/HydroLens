"""Request dependencies: who is calling, and role checks (FR1.5, SEC-1, SEC-4)."""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Role, User
from app.security import ACCESS, Principal, TokenError, decode_token

_bearer = HTTPBearer(auto_error=False)

_UNAUTHORIZED = HTTPException(
    status.HTTP_401_UNAUTHORIZED,
    detail="Your session has expired or is invalid. Please sign in again.",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_principal(creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
                  db: Session = Depends(get_db)) -> Principal:
    """Any signed-in caller: Researcher or Guest. 401 if missing, expired or tampered."""
    if creds is None:
        raise _UNAUTHORIZED
    try:
        claims = decode_token(creds.credentials, ACCESS)
    except TokenError:
        raise _UNAUTHORIZED from None
    sub = claims.get("sub", "")
    if sub.startswith("guest:"):
        return Principal(role=Role.GUEST, guest_id=sub.removeprefix("guest:"))
    user = db.get(User, int(sub)) if sub.isdigit() else None
    if user is None:  # account deleted after the token was issued
        raise _UNAUTHORIZED
    return Principal(role=user.role, user_id=user.id)


def require_researcher(p: Principal = Depends(get_principal)) -> Principal:
    """Researcher-only features, e.g. processing history (FR1.5)."""
    if p.is_guest:
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            detail="This feature needs an account. Please register or sign in.")
    return p
