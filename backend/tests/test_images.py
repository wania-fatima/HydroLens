"""Module 2 (M3): upload, validation, queue, results. FR3.x, FR4.4/4.5, REL-2, SEC-1, SEC-3, SEC-5."""
import io

import numpy as np
import pytest
from PIL import Image as PILImage

from app import storage, worker
from app.database import SessionLocal
from app.inference import RawDetection, StubPredictor
from app.models import Image, ImageStatus

API = "/api/v1"


def make_image(w=640, h=480, fmt="JPEG", mode="RGB") -> bytes:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (h, w, 4 if mode == "RGBA" else 3), dtype=np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(arr, mode).save(buf, fmt)
    return buf.getvalue()


def researcher(client, name="alice"):
    r = client.post(f"{API}/auth/register", json={"email": f"{name}@x.org", "username": name, "password": "ocean1234"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def guest(client):
    return {"Authorization": f"Bearer {client.post(f'{API}/auth/guest').json()['access_token']}"}


def upload(client, headers, data=None, name="reef.jpg", mime="image/jpeg"):
    return client.post(f"{API}/images", headers=headers, files={"file": (name, data or make_image(), mime)})


# ---------------------------------------------------------------- upload + preprocessing
def test_upload_resizes_to_1024_and_makes_thumbnail(client):
    h = researcher(client)
    r = upload(client, h, make_image(2000, 1000))
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "uploaded" and (body["width"], body["height"]) == (1024, 512)  # FR3.5
    thumb = client.get(f"{API}/images/{body['id']}/thumbnail", headers=h)
    assert thumb.status_code == 200 and max(PILImage.open(io.BytesIO(thumb.content)).size) == 256  # FR3.6
    orig = PILImage.open(io.BytesIO(client.get(f"{API}/images/{body['id']}/original", headers=h).content))
    assert orig.size == (1024, 512)


def test_small_images_are_not_enlarged(client):
    body = upload(client, researcher(client), make_image(500, 300)).json()
    assert (body["width"], body["height"]) == (500, 300)  # LI-4: only larger images are reduced


def test_png_with_transparency_is_accepted(client):
    r = upload(client, researcher(client), make_image(300, 200, "PNG", "RGBA"), "a.png", "image/png")
    assert r.status_code == 201


@pytest.mark.parametrize("data, name, mime, expected", [
    (b"hello, not an image", "notes.txt", "text/plain", "not supported"),
    (make_image(fmt="PNG"), "fake.jpg", "image/jpeg", "says it is image/jpeg but its content is image/png"),  # SEC-3
    (make_image()[:300], "cut.jpg", "image/jpeg", "damaged or incomplete"),
    (make_image(10, 10), "tiny.jpg", "image/jpeg", "too small"),
    (b"\xff\xd8\xff" + b"0" * (10 * 1024 * 1024 + 10), "huge.jpg", "image/jpeg", "larger than 10 MB"),
], ids=["not-image", "renamed-png", "truncated", "too-small", "over-10MB"])
def test_invalid_uploads_are_rejected_with_a_reason(client, data, name, mime, expected):
    r = upload(client, researcher(client), data, name, mime)
    assert r.status_code == 422 and expected in r.json()["detail"] and name in r.json()["detail"]
    with SessionLocal() as db:
        assert db.query(Image).count() == 0  # nothing stored


# ---------------------------------------------------------------- queue + processing
def test_process_runs_fifo_and_returns_result(client):
    h = researcher(client)
    a, b = upload(client, h).json()["id"], upload(client, h).json()["id"]
    assert client.post(f"{API}/images/{a}/process", headers=h).json()["queue_position"] == 1
    assert client.post(f"{API}/images/{b}/process", headers=h).json()["queue_position"] == 2
    assert worker.process_next()
    assert client.get(f"{API}/images/{a}", headers=h).json()["status"] == "completed"  # first in, first out
    assert client.get(f"{API}/images/{b}", headers=h).json()["queue_position"] == 1
    assert worker.process_next() and not worker.process_next()  # queue now empty

    body = client.get(f"{API}/images/{a}", headers=h).json()
    res = body["result"]
    assert res["model_version"].startswith("stub") and res["width"] == body["width"]
    assert res["num_detections"] == 0 and res["avg_confidence"] is None  # FR2.7 empty state
    enh = client.get(res["enhanced_image_url"], headers=h)
    assert enh.status_code == 200 and enh.headers["content-type"] == "image/png"  # FR7.2


class FakePredictor(StubPredictor):
    version = "fake-1"

    def predict(self, image_rgb):
        out, _ = super().predict(image_rgb)
        return out, [RawDetection(1, 0.9, 10, 20, 110, 220), RawDetection(3, 0.7, 50, 60, 70, 80)]


def test_detections_are_stored_in_contract_shape(client, monkeypatch):
    monkeypatch.setattr(worker, "get_predictor", lambda: FakePredictor())
    h = researcher(client)
    i = upload(client, h).json()["id"]
    client.post(f"{API}/images/{i}/process", headers=h)
    worker.process_next()
    res = client.get(f"{API}/images/{i}", headers=h).json()["result"]
    assert res["num_detections"] == 2 and res["avg_confidence"] == pytest.approx(0.8)
    assert res["detections"][0] == {"class_id": 1, "class_name": "echinus", "confidence": 0.9,
                                    "bbox": {"x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 220.0}}
    assert res["detections"][1]["class_name"] == "starfish"


def test_a_failed_image_does_not_stop_the_queue(client, monkeypatch):
    class Broken(StubPredictor):
        def predict(self, image_rgb):
            raise RuntimeError("boom")

    h = researcher(client)
    a, b = upload(client, h).json()["id"], upload(client, h).json()["id"]
    client.post(f"{API}/images/{a}/process", headers=h)
    client.post(f"{API}/images/{b}/process", headers=h)
    monkeypatch.setattr(worker, "get_predictor", lambda: Broken())
    worker.process_next()
    monkeypatch.setattr(worker, "get_predictor", lambda: StubPredictor())
    worker.process_next()
    failed = client.get(f"{API}/images/{a}", headers=h).json()
    assert failed["status"] == "failed" and "try again" in failed["error_message"]  # REL-2
    assert client.get(f"{API}/images/{b}", headers=h).json()["status"] == "completed"  # FR4.5
    # retry works
    assert client.post(f"{API}/images/{a}/process", headers=h).json()["status"] == "queued"


def test_interrupted_images_are_requeued_after_restart(client):
    h = researcher(client)
    i = upload(client, h).json()["id"]
    with SessionLocal() as db:
        db.get(Image, i).status = ImageStatus.PROCESSING
        db.commit()
    assert worker.recover_interrupted() == 1
    assert client.get(f"{API}/images/{i}", headers=h).json()["status"] == "queued"


# ---------------------------------------------------------------- cancel (FR3.8)
def test_cancel_removes_upload_and_files(client):
    h = researcher(client)
    i = upload(client, h).json()["id"]
    with SessionLocal() as db:
        keys = [db.get(Image, i).processed_path, db.get(Image, i).thumbnail_path]
    assert client.delete(f"{API}/images/{i}", headers=h).status_code == 204
    assert client.get(f"{API}/images/{i}", headers=h).status_code == 404
    assert not any(storage.path(k).exists() for k in keys)


def test_cannot_cancel_a_finished_image(client):
    h = researcher(client)
    i = upload(client, h).json()["id"]
    client.post(f"{API}/images/{i}/process", headers=h)
    worker.process_next()
    assert client.delete(f"{API}/images/{i}", headers=h).status_code == 409


# ---------------------------------------------------------------- privacy (SEC-1)
def test_nobody_else_can_see_an_image(client):
    alice, bob, g = researcher(client, "alice"), researcher(client, "bob"), guest(client)
    i = upload(client, alice).json()["id"]
    for other in (bob, g):
        assert client.get(f"{API}/images/{i}", headers=other).status_code == 404
        assert client.get(f"{API}/images/{i}/thumbnail", headers=other).status_code == 404
        assert client.post(f"{API}/images/{i}/process", headers=other).status_code == 404
        assert client.delete(f"{API}/images/{i}", headers=other).status_code == 404
    assert client.get(f"{API}/images/{i}").status_code == 401  # not signed in


# ---------------------------------------------------------------- guest limit (FR3.9, SEC-5)
def test_guest_limit_10_per_hour_and_new_session_does_not_reset_it(client):
    g = guest(client)
    for n in range(10):
        assert upload(client, g).status_code == 201
    q = client.get(f"{API}/uploads/quota", headers=g).json()
    assert q == {"unlimited": False, "limit": 10, "used": 10, "remaining": 0,
                 "resets_in_seconds": q["resets_in_seconds"]} and 0 < q["resets_in_seconds"] <= 3601
    r = upload(client, g)
    assert r.status_code == 429 and "Guest limit reached" in r.json()["detail"] and "Retry-After" in r.headers
    assert upload(client, guest(client)).status_code == 429  # fresh guest session, same IP: still blocked


def test_cancelled_upload_frees_a_guest_slot(client):
    g = guest(client)
    ids = [upload(client, g).json()["id"] for _ in range(10)]
    client.delete(f"{API}/images/{ids[0]}", headers=g)
    assert client.get(f"{API}/uploads/quota", headers=g).json()["remaining"] == 1
    assert upload(client, g).status_code == 201


def test_researchers_are_unlimited(client):
    h = researcher(client)
    for _ in range(12):
        assert upload(client, h, make_image(64, 64)).status_code == 201
    assert client.get(f"{API}/uploads/quota", headers=h).json()["unlimited"] is True
