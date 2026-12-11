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
    assert body["role"] == "researcher" and body["access_token"]
    assert "refresh_token" not in body  # never in the body, only in the httpOnly cookie
    cookie = r.headers["set-cookie"]
    assert "hl_refresh=" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert "Path=/api/v1/auth" in cookie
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
    assert "set-cookie" not in r.headers and body["user"] is None  # no refresh token for Guests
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
    register(client)
    refresh = client.cookies.get("hl_refresh")
    assert client.get(f"{API}/me", headers=bearer(refresh)).status_code == 401


# ---------------------------------------------------------------- FR1.6 refresh (+ rotation)
def refresh_with(client, token):
    client.cookies.set("hl_refresh", token, path="/api/v1/auth")
    return client.post(f"{API}/refresh")


def test_refresh_rotates_and_detects_reuse(client):
    register(client)
    old = client.cookies.get("hl_refresh")
    r = client.post(f"{API}/refresh")  # browser sends the cookie automatically
    assert r.status_code == 200
    new = client.cookies.get("hl_refresh")
    assert new and new != old
    assert client.get(f"{API}/me", headers=bearer(r.json()["access_token"])).status_code == 200
    # the old token was used once already -> rejected, and treated as possible theft:
    r = refresh_with(client, old)
    assert r.status_code == 401 and 'hl_refresh=""' in r.headers["set-cookie"]  # dead cookie deleted
    # ... which revokes every session of the user, including the new token
    assert refresh_with(client, new).status_code == 401


def test_refresh_without_cookie_or_with_expired_token(client):
    assert client.post(f"{API}/refresh").status_code == 401
    register(client)
    expired, _ = _encode({"sub": "1", "type": "refresh", "jti": "x"}, timedelta(seconds=-1))
    assert refresh_with(client, expired).status_code == 401


# ---------------------------------------------------------------- FR1.4 logout
def test_logout_revokes_refresh_token(client):
    register(client)
    token = client.cookies.get("hl_refresh")
    r = client.post(f"{API}/logout")
    assert r.status_code == 204 and 'hl_refresh=""' in r.headers["set-cookie"]
    assert refresh_with(client, token).status_code == 401
    with SessionLocal() as db:
        assert db.query(RefreshToken).one().revoked_at is not None
    # logging out twice, with garbage, or with no cookie is harmless and reveals nothing
    assert client.post(f"{API}/logout").status_code == 204
    client.cookies.set("hl_refresh", "garbage", path="/api/v1/auth")
    assert client.post(f"{API}/logout").status_code == 204


# ---------------------------------------------------------------- password-guessing protection
def login(client, identifier="alice_r", password="wrongPass1"):
    return client.post(f"{API}/login", json={"identifier": identifier, "password": password})


def test_account_locks_after_5_failures(client):
    register(client)
    for _ in range(4):
        assert login(client).status_code == 401
    r = login(client)  # 5th failure triggers the lock
    assert r.status_code == 429 and "wait 5 minutes" in r.json()["detail"]
    assert int(r.headers["Retry-After"]) > 0
    # even the right password is refused while locked
    assert login(client, password=ALICE["password"]).status_code == 429
    # other accounts are unaffected
    register(client, email="b@example.com", username="bob_r")
    assert login(client, "bob_r", ALICE["password"]).status_code == 200


def test_success_resets_failure_count(client):
    register(client)
    for _ in range(4):
        login(client)
    assert login(client, password=ALICE["password"]).status_code == 200
    for _ in range(4):
        assert login(client).status_code == 401  # count started again from zero


def test_ip_lock_stops_guessing_across_many_accounts(client):
    for i in range(19):
        assert login(client, f"nobody{i}").status_code == 401
    assert login(client, "nobody19").status_code == 429  # 20th failure from the same IP


def test_limiter_unlocks_after_lockout():
    from app.ratelimit import FailureLimiter

    now = [0.0]
    lim = FailureLimiter(max_failures=2, window_s=60, lockout_s=300, clock=lambda: now[0])
    lim.fail("k"); lim.fail("k")
    assert lim.retry_after("k") == 301
    now[0] = 301
    assert lim.retry_after("k") == 0
    now[0] = 400; lim.fail("k"); now[0] = 470; lim.fail("k")  # failures 70 s apart: outside window
    assert lim.retry_after("k") == 0


# ---------------------------------------------------------------- FR1.7 keep Guest results
ROOT = "/api/v1"


def _guest_with_images(client, n=2):
    from tests.test_images import upload
    g = {"Authorization": f"Bearer {client.post(f'{ROOT}/auth/guest').json()['access_token']}"}
    ids = [upload(client, g).json()["id"] for _ in range(n)]
    return g, ids


def test_register_keeps_guest_results(client):
    g, ids = _guest_with_images(client)
    r = client.post(f"{ROOT}/auth/register", headers=g,
                    json={"email": "kai@x.org", "username": "kai", "password": "ocean1234"})
    assert r.status_code == 201 and r.json()["claimed_images"] == 2
    h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    for i in ids:  # now the Researcher's, and no longer the Guest's
        assert client.get(f"{ROOT}/images/{i}", headers=h).status_code == 200
        assert client.get(f"{ROOT}/images/{i}", headers=g).status_code == 404
    from app.database import SessionLocal
    from app.models import Image
    with SessionLocal() as db:
        assert all(db.get(Image, i).guest_id is None for i in ids)  # so the 24 h guest clean-up skips them


def test_login_keeps_guest_results_and_others_cannot_claim(client):
    client.post(f"{ROOT}/auth/register", json={"email": "kai@x.org", "username": "kai", "password": "ocean1234"})
    g, ids = _guest_with_images(client, 1)
    # no token, a forged token or a Researcher token claim nothing
    for headers in ({}, {"Authorization": "Bearer not-a-token"}):
        r = client.post(f"{ROOT}/auth/login", headers=headers, json={"identifier": "kai", "password": "ocean1234"})
        assert r.json()["claimed_images"] == 0
    other = client.post(f"{ROOT}/auth/register", json={"email": "eve@x.org", "username": "eve", "password": "ocean1234"})
    r = client.post(f"{ROOT}/auth/login", headers={"Authorization": f"Bearer {other.json()['access_token']}"},
                    json={"identifier": "kai", "password": "ocean1234"})
    assert r.json()["claimed_images"] == 0
    r = client.post(f"{ROOT}/auth/login", headers=g, json={"identifier": "kai", "password": "ocean1234"})
    assert r.json()["claimed_images"] == 1
    bad = client.post(f"{ROOT}/auth/login", headers=g, json={"identifier": "kai", "password": "wrong-pass1"})
    assert bad.status_code == 401  # a failed sign-in never moves anything
