"""Passwords and tokens (Module 1: FR1.1, FR1.2, FR1.4, FR1.6, SEC-2, SEC-4).

Three token kinds, all signed JWTs (HS256, JWT_SECRET):
  access   15 min, sent as "Authorization: Bearer ..." on every API call
  refresh  7 days, only used at /auth/refresh; its id (jti) is stored in refresh_tokens so
           logout can revoke it, and it is rotated (old one revoked) every time it is used
  guest    access token for "Continue as Guest" (FR1.3); no account, no refresh token
"""
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import bcrypt
from jose import JWTError, jwt

from app.config import get_settings

settings = get_settings()

ACCESS, REFRESH = "access", "refresh"


# ---------------------------------------------------------------- passwords (SEC-2)
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except ValueError:
        return False


# A real hash to compare against when the user does not exist, so a login for an unknown
# account takes as long as one with a wrong password (no account-existence timing leak).
DUMMY_HASH = hash_password("timing-equaliser-not-a-real-password")


# ---------------------------------------------------------------- tokens
def _now() -> datetime:
    return datetime.now(timezone.utc)


def _encode(claims: dict, lifetime: timedelta) -> tuple[str, datetime]:
    exp = _now() + lifetime
    token = jwt.encode({**claims, "iat": _now(), "exp": exp}, settings.jwt_secret, settings.jwt_algorithm)
    return token, exp


def create_access_token(user_id: int, role: str) -> str:
    return _encode({"sub": str(user_id), "role": role, "type": ACCESS},
                   timedelta(minutes=settings.access_token_minutes))[0]


def create_guest_token() -> tuple[str, str]:
    guest_id = uuid.uuid4().hex
    token, _ = _encode({"sub": f"guest:{guest_id}", "role": "guest", "type": ACCESS},
                       timedelta(hours=settings.guest_token_hours))
    return token, guest_id


def create_refresh_token(user_id: int) -> tuple[str, str, datetime]:
    """Returns (token, jti, expires_at). The caller stores jti in refresh_tokens."""
    jti = uuid.uuid4().hex
    token, exp = _encode({"sub": str(user_id), "type": REFRESH, "jti": jti},
                         timedelta(days=settings.refresh_token_days))
    return token, jti, exp


class TokenError(Exception):
    pass


def decode_token(token: str, expected_type: str) -> dict:
    try:
        claims = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except JWTError as e:  # bad signature, malformed, or expired
        raise TokenError(str(e)) from e
    if claims.get("type") != expected_type:
        raise TokenError("wrong token type")
    return claims


@dataclass(frozen=True)
class Principal:
    """Who is calling: a Researcher (user_id set) or a Guest (guest_id set)."""

    role: str
    user_id: int | None = None
    guest_id: str | None = None

    @property
    def is_guest(self) -> bool:
        return self.role == "guest"
