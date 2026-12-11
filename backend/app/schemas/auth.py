"""Request/response shapes for Module 1 (User Session Management).

Validation messages follow USE-2: each says what is wrong and how to fix it.
"""
import re
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field, field_validator

USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,30}$")


class RegisterRequest(BaseModel):
    email: EmailStr
    username: str
    password: str = Field(max_length=128)

    @field_validator("email")
    @classmethod
    def _lower_email(cls, v: str) -> str:
        return v.lower()

    @field_validator("username")
    @classmethod
    def _username(cls, v: str) -> str:
        v = v.strip()
        if not USERNAME_RE.fullmatch(v):
            raise ValueError("Username must be 3-30 characters: letters, numbers or underscore.")
        return v

    @field_validator("password")
    @classmethod
    def _password(cls, v: str) -> str:
        if len(v) < 8 or not re.search(r"[A-Za-z]", v) or not re.search(r"\d", v):
            raise ValueError("Password must be at least 8 characters and contain a letter and a number.")
        return v


class LoginRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=255, description="Email or username")
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    id: int
    email: str
    username: str
    role: str
    created_at: datetime

    model_config = {"from_attributes": True}


class SessionOut(BaseModel):
    """Returned by register, login, guest and refresh."""

    access_token: str  # the refresh token is never in the body: it is set as an httpOnly cookie
    token_type: str = "bearer"
    expires_in: int  # access token lifetime, seconds
    role: str
    user: UserOut | None = None  # None for Guests
    claimed_images: int = 0  # Guest images moved into the account at register / sign-in (FR1.7)
