"""Module 1 (M1): FR1.1-FR1.6, SEC-2, SEC-4, USE-2."""
from datetime import timedelta

import pytest
from fastapi import HTTPException

from app.database import SessionLocal
from app.deps import require_researcher
from app.models import RefreshToken, User
from app.security import Principal, _encode

API = "/api/v1/auth"
ALICE = {"email": "Alice@Example.com", "username": "alice_r", "password": "seaUrchin42"}


def register(client, **over):
    return client.post(f"{API}/register", json={**ALICE, **over})


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------- FR1.1 register
def test_register_signs_in_and_hashes_password(client):
    r = register(client)
    assert r.status_code == 201
    body = r.json()
    assert body["role"] == "researcher" and body["access_token"] and body["refresh_token"]
    assert body["user"]["email"] == "alice@example.com"  # stored lower-case
    assert body["expires_in"] == 15 * 60  # FR1.2: 15-minute access token
    with SessionLocal() as db:
        stored = db.query(User).one().password_hash
    assert stored.startswith("$2b$") and ALICE["password"] not in stored  # SEC-2: bcrypt only


def test_register_rejects_duplicates(client):
    register(client)
    r = register(client, username="other")
    assert r.status_code == 409 and "email already exists" in r.json()["detail"]
    r = register(client, email="new@example.com", username="ALICE_R")  # case-insensitive
    assert r.status_code == 409 and "username is taken" in r.json()["detail"]


@pytest.mark.parametrize("over, expected", [
    ({"password": "short1"}, "at least 8 characters"),
    ({"password": "nodigitshere"}, "a letter and a number"),
    ({"email": "not-an-email"}, "valid email address"),
    ({"username": "a b"}, "3-30 characters"),
])
def test_register_validation_messages_are_readable(client, over, expected):
    r = register(client, **over)
    assert r.status_code == 422
    assert expected in r.json()["detail"]  # USE-2: one plain sentence, not a raw error list


def test_missing_field_message(client):
    r = client.post(f"{API}/register", json={"email": "a@b.com", "username": "abc"})
    assert r.status_code == 422 and r.json()["detail"] == "Please fill in the password field."


# ---------------------------------------------------------------- FR1.2 login
@pytest.mark.parametrize("identifier", ["alice@example.com", "ALICE@example.com", "alice_r", "Alice_R"])
def test_login_with_email_or_username(client, identifier):
    register(client)
    r = client.post(f"{API}/login", json={"identifier": identifier, "password": ALICE["password"]})
    assert r.status_code == 200 and r.json()["user"]["username"] == "alice_r"


def test_login_failures_look_identical(client):
    register(client)
    wrong_pw = client.post(f"{API}/login", json={"identifier": "alice_r", "password": "wrongPass1"})
    no_user = client.post(f"{API}/login", json={"identifier": "nobody", "password": "wrongPass1"})
    assert wrong_pw.status_code == no_user.status_code == 401
    assert wrong_pw.json() == no_user.json()  # does not reveal which accounts exist


# ---------------------------------------------------------------- FR1.3 guest, FR1.5 roles
def test_guest_session(client):
    r = client.post(f"{API}/guest")
    body = r.json()
    assert r.status_code == 200 and body["role"] == "guest"
    assert body["refresh_token"] is None and body["user"] is None
    me = client.get(f"{API}/me", headers=bearer(body["access_token"]))
    assert me.json() == {"role": "guest", "user": None}


def test_researcher_only_features_block_guests():
    with pytest.raises(HTTPException) as e:
        require_researcher(Principal(role="guest", guest_id="x"))
    assert e.value.status_code == 403
    assert require_researcher(Principal(role="researcher", user_id=1)).user_id == 1


# ---------------------------------------------------------------- access token checks (SEC-4)
def test_me_requires_valid_token(client):
    token = register(client).json()["access_token"]
    assert client.get(f"{API}/me", headers=bearer(token)).json()["user"]["username"] == "alice_r"
    assert client.get(f"{API}/me").status_code == 401
    assert client.get(f"{API}/me", headers=bearer(token[:-3] + "abc")).status_code == 401  # tampered
    expired, _ = _encode({"sub": "1", "role": "researcher", "type": "access"}, timedelta(seconds=-1))
    assert client.get(f"{API}/me", headers=bearer(expired)).status_code == 401


def test_refresh_token_cannot_be_used_as_access_token(client):
    refresh = register(client).json()["refresh_token"]
    assert client.get(f"{API}/me", headers=bearer(refresh)).status_code == 401


# ---------------------------------------------------------------- FR1.6 refresh (+ rotation)
def test_refresh_rotates_and_detects_reuse(client):
    old = register(client).json()["refresh_token"]
    r = client.post(f"{API}/refresh", json={"refresh_token": old})
    assert r.status_code == 200
    new = r.json()["refresh_token"]
    assert new != old and client.get(f"{API}/me", headers=bearer(r.json()["access_token"])).status_code == 200
    # the old token was used once already -> rejected, and treated as possible theft:
    assert client.post(f"{API}/refresh", json={"refresh_token": old}).status_code == 401
    # ... which revokes every session of the user, including the new token
    assert client.post(f"{API}/refresh", json={"refresh_token": new}).status_code == 401


def test_expired_refresh_token_rejected(client):
    register(client)
    expired, _ = _encode({"sub": "1", "type": "refresh", "jti": "x"}, timedelta(seconds=-1))
    assert client.post(f"{API}/refresh", json={"refresh_token": expired}).status_code == 401


# ---------------------------------------------------------------- FR1.4 logout
def test_logout_revokes_refresh_token(client):
    refresh = register(client).json()["refresh_token"]
    assert client.post(f"{API}/logout", json={"refresh_token": refresh}).status_code == 204
    assert client.post(f"{API}/refresh", json={"refresh_token": refresh}).status_code == 401
    with SessionLocal() as db:
        assert db.query(RefreshToken).one().revoked_at is not None
    # logging out twice, or with garbage, is harmless and reveals nothing
    assert client.post(f"{API}/logout", json={"refresh_token": refresh}).status_code == 204
    assert client.post(f"{API}/logout", json={"refresh_token": "garbage"}).status_code == 204
