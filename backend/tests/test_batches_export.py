"""M4 batches (FR4.1-FR4.6), M7 export (FR7.2, FR7.3) and Guest data retention (SEC-7)."""
import csv
import io
from datetime import datetime, timedelta, timezone

from app import storage, worker
from app.database import SessionLocal
from app.inference import StubPredictor
from app.models import Batch, Image
from tests.test_images import API, FakePredictor, guest, make_image, researcher, upload


def add(client, h, batch_id, data=None, name="reef.jpg", mime="image/jpeg"):
    return client.post(f"{API}/images", headers=h, data={"batch_id": str(batch_id)},
                       files={"file": (name, data or make_image(), mime)})


# ---------------------------------------------------------------- M4 batches
def test_batch_flow_counts_order_and_failures(client, monkeypatch):
    h = researcher(client)
    b = client.post(f"{API}/batches", headers=h, json={"name": "  Reef   survey "}).json()
    assert b["name"] == "Reef survey" and b["counts"]["total"] == 0
    ids = [add(client, h, b["id"]).json()["id"] for _ in range(3)]
    bad = add(client, h, b["id"], b"not an image", "notes.txt", "text/plain")
    assert bad.status_code == 422  # FR4.2: rejected with a reason, the rest of the batch is unaffected

    started = client.post(f"{API}/batches/{b['id']}/start", headers=h).json()
    assert started["counts"] == {"total": 3, "uploaded": 0, "queued": 3, "processing": 0, "completed": 0, "failed": 0}
    assert [i["queue_position"] for i in started["images"]] == [1, 2, 3]  # FR4.4 submission order

    class FailSecond(StubPredictor):
        calls = 0

        def predict(self, rgb):
            FailSecond.calls += 1
            if FailSecond.calls == 2:
                raise RuntimeError("boom")
            return super().predict(rgb)

    pred = FailSecond()
    monkeypatch.setattr(worker, "get_predictor", lambda: pred)
    worker.process_next()
    mid = client.get(f"{API}/batches/{b['id']}", headers=h).json()
    assert mid["counts"]["completed"] == 1 and mid["percent_complete"] == 33  # FR4.3
    while worker.process_next():
        pass
    done = client.get(f"{API}/batches/{b['id']}", headers=h).json()
    assert [i["status"] for i in done["images"]] == ["completed", "failed", "completed"]  # FR4.5
    assert done["percent_complete"] == 100 and [i["id"] for i in done["images"]] == ids


def test_batch_validation_privacy_and_listing(client):
    h, other = researcher(client, "alice"), researcher(client, "bob")
    r = client.post(f"{API}/batches", headers=h, json={"name": "   "})
    assert r.status_code == 422 and "give the batch a name" in r.json()["detail"]
    b = client.post(f"{API}/batches", headers=h, json={"name": "Mine"}).json()
    assert client.get(f"{API}/batches/{b['id']}", headers=other).status_code == 404  # SEC-1
    assert add(client, other, b["id"]).status_code == 404  # cannot add to someone else's batch
    assert client.post(f"{API}/batches/{b['id']}/start", headers=h).status_code == 409  # empty batch
    assert [x["name"] for x in client.get(f"{API}/batches", headers=h).json()] == ["Mine"]
    assert client.get(f"{API}/batches", headers=other).json() == []


def test_batches_are_for_researchers_only(client):
    g = guest(client)  # FR4.1: Guests process single images; batches need an account
    for method, path in (("post", "/batches"), ("get", "/batches"), ("get", "/batches/1"),
                         ("post", "/batches/1/start"), ("get", "/batches/1/report.csv")):
        r = getattr(client, method)(f"{API}{path}", headers=g, **({"json": {"name": "x"}} if method == "post" else {}))
        assert r.status_code == 403 and "account" in r.json()["detail"]
    with SessionLocal() as db:  # a Guest can never upload into someone's batch either
        db.add(Batch(id=50, name="theirs", guest_id="someone"))
        db.commit()
    assert add(client, g, 50).status_code == 404


def test_batch_species_summary_and_csv_report(client, monkeypatch):
    monkeypatch.setattr(worker, "get_predictor", lambda: FakePredictor())  # echinus 0.9 + starfish 0.7
    h = researcher(client)
    b = client.post(f"{API}/batches", headers=h, json={"name": "Reef survey, site B"}).json()
    assert b["summary"]["detections"] == 0 and b["summary"]["species"]["echinus"] == 0
    add(client, h, b["id"], name="a.jpg")
    add(client, h, b["id"], name="=cmd.jpg")  # looks like a spreadsheet formula
    client.post(f"{API}/batches/{b['id']}/start", headers=h)
    worker.process_next()
    worker.process_next()

    s = client.get(f"{API}/batches/{b['id']}", headers=h).json()["summary"]  # FR4.7
    assert s["images_completed"] == 2 and s["detections"] == 4
    assert s["species"] == {"holothurian": 0, "echinus": 2, "scallop": 0, "starfish": 2}
    assert s["images_with_species"]["echinus"] == 2 and abs(s["avg_confidence"] - 0.8) < 1e-6

    r = client.get(f"{API}/batches/{b['id']}/report.csv", headers=h)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert 'filename="hydrolens_Reef_survey__site_B_species.csv"' in r.headers["content-disposition"]
    rows = list(csv.reader(io.StringIO(r.text.lstrip("\ufeff"))))
    head = rows[0]
    assert head[:7] == ["image_id", "file_name", "batch", "status", "uploaded_at", "processed_at", "detections"]
    first = dict(zip(head, rows[1]))
    assert first["file_name"] == "a.jpg" and first["echinus"] == "1" and first["starfish"] == "1"
    assert dict(zip(head, rows[2]))["file_name"] == "'=cmd.jpg"  # never runs as a formula
    other = researcher(client, "eve")
    assert client.get(f"{API}/batches/{b['id']}/report.csv", headers=other).status_code == 404  # SEC-1


def test_guest_limit_still_counts_single_uploads(client):
    g = guest(client)
    codes = [upload(client, g).status_code for _ in range(11)]
    assert codes == [201] * 10 + [429]  # FR3.9


# ---------------------------------------------------------------- M7 export
def test_export_json_and_png(client, monkeypatch):
    monkeypatch.setattr(worker, "get_predictor", lambda: FakePredictor())
    h = researcher(client)
    i = upload(client, h, make_image(900, 600), name="Reef sample #4.jpg").json()["id"]
    assert client.get(f"{API}/images/{i}/export", headers=h).status_code == 409  # not processed yet
    client.post(f"{API}/images/{i}/process", headers=h)
    worker.process_next()

    r = client.get(f"{API}/images/{i}/export", headers=h)
    assert r.status_code == 200
    assert r.headers["content-disposition"] == 'attachment; filename="Reef_sample_4_detections.json"'
    body = r.json()
    assert body["format"] == "hydrolens-result/1"
    assert body["image"]["file_name"] == "Reef sample #4.jpg" and (body["image"]["width"], body["image"]["height"]) == (900, 600)
    assert body["model"]["version"] == "fake-1" and body["summary"]["num_detections"] == 2
    assert body["detections"][0]["bbox"] == {"x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 220.0}

    png = client.get(f"{API}/images/{i}/enhanced", headers=h)
    assert png.headers["content-type"] == "image/png" and "Reef_sample_4_enhanced.png" in png.headers["content-disposition"]
    assert client.get(f"{API}/images/{i}/export", headers=researcher(client, "eve")).status_code == 404


# ---------------------------------------------------------------- retention (SEC-7)
def test_guest_data_is_deleted_after_24_hours(client):
    g, h = guest(client), researcher(client)
    old_guest = upload(client, g).json()["id"]
    client.post(f"{API}/images/{old_guest}/process", headers=g)
    worker.process_next()
    fresh_guest = upload(client, g).json()["id"]
    old_researcher = upload(client, h).json()["id"]
    with SessionLocal() as db:  # a Guest batch from before batches became Researcher-only
        guest_id = db.get(Image, old_guest).guest_id
        db.add(Batch(id=77, name="Old", guest_id=guest_id))
        db.commit()
    b = {"id": 77}
    with SessionLocal() as db:
        long_ago = datetime.now(timezone.utc) - timedelta(hours=25)
        for i in (old_guest, old_researcher):
            db.get(Image, i).created_at = long_ago
        db.get(Batch, b["id"]).created_at = long_ago
        enhanced = db.get(Image, old_guest).result.enhanced_path
        db.commit()

    assert worker.cleanup_guest_data() == 1
    with SessionLocal() as db:
        assert db.get(Image, old_guest) is None  # deleted, with its result
        assert db.get(Image, fresh_guest) is not None  # younger than 24 h: kept
        assert db.get(Image, old_researcher) is not None  # Researchers keep their history
        assert db.get(Batch, b["id"]) is None  # empty old guest batch removed
    assert not storage.path(enhanced).exists()  # files removed too
