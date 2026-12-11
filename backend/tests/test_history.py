"""M6 Processing History (FR6.1-FR6.3, SEC-1, FR1.5) and the retention rules (docs/data_retention.md:
FR6.4-FR6.6, REL-5)."""
import io
import json
import zipfile
from datetime import datetime, timedelta, timezone

from PIL import Image as PILImage

from app import storage, worker
from app.database import SessionLocal
from app.models import Image, ImageStatus
from tests.test_images import API, FakePredictor, guest, make_image, researcher, upload


def processed(client, h, name="reef.jpg", n=1):
    """Upload and process n images; returns their ids (oldest first)."""
    ids = []
    for _ in range(n):
        i = upload(client, h, name=name).json()["id"]
        client.post(f"{API}/images/{i}/process", headers=h)
        ids.append(i)
    while worker.process_next():
        pass
    return ids


def age(image_id, **delta):
    """Pretend an image was uploaded/processed some time ago."""
    with SessionLocal() as db:
        img = db.get(Image, image_id)
        when = datetime.now(timezone.utc) - timedelta(**delta)
        img.created_at = img.completed_at = when
        db.commit()


def history(client, h, **params):
    return client.get(f"{API}/history", headers=h, params=params)


# ---------------------------------------------------------------- FR6.1, FR6.2, FR1.5, SEC-1
def test_history_newest_first_with_card_fields(client, monkeypatch):
    monkeypatch.setattr(worker, "get_predictor", lambda: FakePredictor())
    h = researcher(client)
    first, second = processed(client, h, n=2)
    upload(client, h)  # uploaded but never processed: not history
    body = history(client, h).json()
    assert body["total"] == 2 and [i["id"] for i in body["items"]] == [second, first]  # newest first
    card = body["items"][0]
    assert card["file_name"] == "reef.jpg" and card["status"] == "completed" and card["processed_at"]
    assert card["num_detections"] == 2 and card["species"] == {"echinus": 1, "starfish": 1}
    assert card["thumbnail_url"] == f"{API}/images/{second}/thumbnail" and card["enhanced_cached"] is True
    assert client.get(card["thumbnail_url"], headers=h).status_code == 200


def test_history_is_for_researchers_only_and_private(client):
    alice, bob = researcher(client, "alice"), researcher(client, "bob")
    [mine] = processed(client, alice)
    assert history(client, bob).json()["items"] == []  # SEC-1
    assert client.delete(f"{API}/history/{mine}", headers=bob).status_code == 404
    g = guest(client)
    r = history(client, g)
    assert r.status_code == 403 and "account" in r.json()["detail"]  # FR1.5
    for path in ("/history/usage", "/history/export"):
        assert client.get(f"{API}{path}", headers=g).status_code == 403
    assert client.get(f"{API}/history").status_code == 401


def test_paging_filter_and_search(client, monkeypatch):
    h = researcher(client)
    processed(client, h, name="reef_a.jpg", n=3)
    processed(client, h, name="deep 100%.jpg")

    class Boom(FakePredictor):
        def predict(self, rgb):
            raise RuntimeError("boom")

    monkeypatch.setattr(worker, "get_predictor", lambda: Boom())
    [bad] = processed(client, h, name="reef_bad.jpg")

    p1 = history(client, h, page=1, page_size=2).json()
    p3 = history(client, h, page=3, page_size=2).json()
    assert (p1["total"], p1["pages"], len(p1["items"]), len(p3["items"])) == (5, 3, 2, 1)
    assert [i["id"] for i in history(client, h, status="failed").json()["items"]] == [bad]
    failed = history(client, h, status="failed").json()["items"][0]
    assert failed["num_detections"] is None and failed["error_message"]
    assert history(client, h, q="REEF").json()["total"] == 4  # case-insensitive
    assert history(client, h, q="100%").json()["total"] == 1  # % is literal, not a wildcard
    assert history(client, h, q="p_1").json()["total"] == 0    # so is _ ("deep 100%" must not match)
    assert history(client, h, status="nope").status_code == 422


# ---------------------------------------------------------------- FR6.3: reopen the full result
def test_history_item_reopens_full_result(client, monkeypatch):
    monkeypatch.setattr(worker, "get_predictor", lambda: FakePredictor())
    h = researcher(client)
    [i] = processed(client, h)
    item = history(client, h).json()["items"][0]
    full = client.get(f"{API}/images/{item['id']}", headers=h).json()
    assert full["result"]["num_detections"] == item["num_detections"] == 2
    assert client.get(full["result"]["enhanced_image_url"], headers=h).status_code == 200


# ---------------------------------------------------------------- FR6.5 delete + export
def test_delete_item_removes_files(client):
    h = researcher(client)
    [i] = processed(client, h)
    with SessionLocal() as db:
        img = db.get(Image, i)
        keys = [img.original_path, img.processed_path, img.thumbnail_path, img.result.enhanced_path]
    assert client.delete(f"{API}/history/{i}", headers=h).status_code == 204
    assert all(not storage.path(k).exists() for k in keys)
    assert history(client, h).json()["total"] == 0
    assert client.get(f"{API}/images/{i}", headers=h).status_code == 404

    queued = upload(client, h).json()["id"]
    client.post(f"{API}/images/{queued}/process", headers=h)
    r = client.delete(f"{API}/history/{queued}", headers=h)
    assert r.status_code == 409 and "queue" in r.json()["detail"]


def test_export_zip_has_json_and_images(client, monkeypatch):
    monkeypatch.setattr(worker, "get_predictor", lambda: FakePredictor())
    h = researcher(client)
    ok = processed(client, h, name="reef one.jpg")[0]

    class Boom(FakePredictor):
        def predict(self, rgb):
            raise RuntimeError("boom")

    monkeypatch.setattr(worker, "get_predictor", lambda: Boom())
    bad = processed(client, h, name="bad.jpg")[0]

    r = client.get(f"{API}/history/export", headers=h)
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert "hydrolens_history_" in r.headers["content-disposition"]
    z = zipfile.ZipFile(io.BytesIO(r.content))
    index = json.loads(z.read("history.json"))
    assert index["format"] == "hydrolens-history/1" and index["count"] == 2 and index["user"] == "alice"
    good = next(e for e in index["items"] if e["image"]["id"] == ok)
    assert len(good["detections"]) == 2
    for f in good["files"].values():
        assert f in z.namelist()
    assert PILImage.open(io.BytesIO(z.read(good["files"]["enhanced"]))).format == "PNG"
    failed = next(e for e in index["items"] if e["image"]["id"] == bad)
    assert failed["status"] == "failed"


# ---------------------------------------------------------------- FR6.6 usage
def test_usage_counts_files_and_warns_at_80_percent(client, monkeypatch):
    h = researcher(client)
    processed(client, h, n=2)
    u = client.get(f"{API}/history/usage", headers=h).json()
    assert u["images"] == 2 and u["used_bytes"] > 0 and u["warning"] is False
    assert u["retention_years"] == 5 and u["enhanced_cache_days"] == 90 and u["original_retention_days"] == 30

    from app.routers import history as hist
    monkeypatch.setattr(hist.settings, "user_storage_quota_gb", u["used_bytes"] / 0.85 / 1024 ** 3)
    u = client.get(f"{API}/history/usage", headers=h).json()
    assert 84 < u["percent"] < 86 and u["warning"] is True


# ---------------------------------------------------------------- retention tiers + REL-5
def test_retention_tiers(client):
    h, g = researcher(client), guest(client)
    fresh, old_view, ancient = processed(client, h, n=3)
    never = upload(client, h).json()["id"]
    [guest_img] = processed(client, g)
    with SessionLocal() as db:
        keys = {i: (db.get(Image, i).original_path, db.get(Image, i).result.enhanced_path, db.get(Image, i).processed_path)
                for i in (fresh, old_view)}
    age(old_view, days=120)   # past the 90-day enhanced cache and the 30-day original limit
    age(ancient, days=365 * 5 + 2)  # past the 5-year history limit
    age(never, days=31)       # uploaded, never processed
    age(guest_img, days=120)  # Guest data is SEC-7's job, not this one

    counts = worker.cleanup_researcher_data()
    assert counts == {"expired_items": 1, "enhanced_cache": 1, "originals": 1, "unprocessed_uploads": 1}
    with SessionLocal() as db:
        assert db.get(Image, ancient) is None and db.get(Image, never) is None
        o = db.get(Image, old_view)
        assert o.original_path is None and o.result.enhanced_path is None
        assert o.processed_path and o.thumbnail_path and len(o.result.detections) >= 0  # the record stays
        f = db.get(Image, fresh)
        assert f.original_path and f.result.enhanced_path  # recent items untouched
        assert db.get(Image, guest_img) is not None
    assert not storage.path(keys[old_view][0]).exists() and not storage.path(keys[old_view][1]).exists()
    assert storage.path(keys[old_view][2]).exists()
    assert worker.cleanup_researcher_data() == {k: 0 for k in counts}  # idempotent


def test_recently_viewed_enhanced_image_stays_cached(client):
    h = researcher(client)
    [i] = processed(client, h)
    age(i, days=120)
    client.get(f"{API}/images/{i}/enhanced", headers=h)  # opened today
    worker.cleanup_researcher_data()
    with SessionLocal() as db:
        assert db.get(Image, i).result.enhanced_path is not None


def test_expired_enhanced_image_is_rebuilt_identically(client):
    """REL-5: same model version -> the rebuilt PNG is pixel-identical to the first one."""
    h = researcher(client)
    [i] = processed(client, h)
    first = client.get(f"{API}/images/{i}/enhanced", headers=h).content
    age(i, days=120)
    with SessionLocal() as db:  # also forget the view we just made
        db.get(Image, i).last_viewed_at = None
        db.commit()
    worker.cleanup_researcher_data()
    item = history(client, h).json()["items"][0]
    assert item["enhanced_cached"] is False and item["status"] == "completed"

    again = client.get(f"{API}/images/{i}/enhanced", headers=h)
    assert again.status_code == 200
    a = PILImage.open(io.BytesIO(first))
    b = PILImage.open(io.BytesIO(again.content))
    assert a.size == b.size and a.tobytes() == b.tobytes()
    assert history(client, h).json()["items"][0]["enhanced_cached"] is True


def test_busy_images_are_never_cleaned(client):
    h = researcher(client)
    i = upload(client, h).json()["id"]
    client.post(f"{API}/images/{i}/process", headers=h)
    age(i, days=365 * 6)
    worker.cleanup_researcher_data()
    with SessionLocal() as db:
        assert db.get(Image, i).status == ImageStatus.QUEUED


# ---------------------------------------------------------------- level-ups: bulk actions, stats, account deletion
def test_bulk_delete_skips_others_and_busy_items(client):
    alice, bob = researcher(client, "alice"), researcher(client, "bob")
    a1, a2 = processed(client, alice, n=2)
    [b1] = processed(client, bob)
    busy = upload(client, alice).json()["id"]
    client.post(f"{API}/images/{busy}/process", headers=alice)
    r = client.post(f"{API}/history/delete", headers=alice, json={"ids": [a1, b1, busy, a2, a1, 999999]})
    assert r.status_code == 200
    body = r.json()
    assert body["deleted"] == [a1, a2]
    assert {s["id"]: s["reason"] for s in body["skipped"]} == {
        b1: "Not found.", busy: "Still in the processing queue.", 999999: "Not found."}
    assert history(client, bob).json()["total"] == 1  # Bob's item untouched (SEC-1)
    assert client.post(f"{API}/history/delete", headers=alice, json={"ids": []}).status_code == 422
    assert client.post(f"{API}/history/delete", headers=guest(client), json={"ids": [b1]}).status_code == 403


def test_export_selected_ids_only_own_items(client):
    alice, bob = researcher(client, "alice"), researcher(client, "bob")
    a1, a2, a3 = processed(client, alice, n=3)
    [b1] = processed(client, bob)
    r = client.get(f"{API}/history/export", headers=alice, params={"ids": f"{a1},{a3},{b1}"})
    assert r.status_code == 200 and "hydrolens_selection_" in r.headers["content-disposition"]
    index = json.loads(zipfile.ZipFile(io.BytesIO(r.content)).read("history.json"))
    assert sorted(e["image"]["id"] for e in index["items"]) == [a1, a3]  # never Bob's
    assert client.get(f"{API}/history/export", headers=alice, params={"ids": "1;drop"}).status_code == 422
    assert client.get(f"{API}/history/export", headers=alice, params={"ids": str(b1)}).status_code == 404


def test_stats_for_dashboard(client, monkeypatch):
    monkeypatch.setattr(worker, "get_predictor", lambda: FakePredictor())
    h = researcher(client)
    ids = processed(client, h, n=3)
    age(ids[0], days=3)
    age(ids[1], days=40)  # outside the 30-day chart, still in the totals

    class Boom(FakePredictor):
        def predict(self, rgb):
            raise RuntimeError("boom")

    monkeypatch.setattr(worker, "get_predictor", lambda: Boom())
    processed(client, h)
    upload(client, h)  # never processed: not counted
    s = client.get(f"{API}/history/stats", headers=h).json()
    assert (s["processed"], s["completed"], s["failed"], s["detections"]) == (4, 3, 1, 6)
    assert s["species"] == {"holothurian": 0, "echinus": 3, "scallop": 0, "starfish": 3}
    assert s["avg_confidence"] == 0.8
    assert len(s["daily"]) == 30 and s["daily"][-1]["date"] == datetime.now(timezone.utc).date().isoformat()
    assert s["daily"][-1]["count"] == 2 and s["daily"][-4]["count"] == 1 and sum(d["count"] for d in s["daily"]) == 3
    assert client.get(f"{API}/history/stats", headers=guest(client)).status_code == 403
    assert client.get(f"{API}/history/stats", headers=researcher(client, "bob")).json()["processed"] == 0


def test_delete_account_removes_everything(client):
    h = researcher(client, "alice")
    other = researcher(client, "bob")
    ids = processed(client, h, n=2)
    client.post(f"{API}/batches", headers=h, json={"name": "Survey"})
    with SessionLocal() as db:
        keys = [k for i in ids for k in (db.get(Image, i).processed_path, db.get(Image, i).result.enhanced_path)]
    [kept] = processed(client, other)

    r = client.request("DELETE", f"{API}/auth/me", headers=h, json={"password": "wrong-pass1"})
    assert r.status_code == 403 and "not deleted" in r.json()["detail"]
    assert client.get(f"{API}/auth/me", headers=h).status_code == 200

    r = client.request("DELETE", f"{API}/auth/me", headers=h, json={"password": "ocean1234"})
    assert r.status_code == 204
    assert all(not storage.path(k).exists() for k in keys)
    assert client.get(f"{API}/auth/me", headers=h).status_code == 401  # the old token is dead
    login = client.post(f"{API}/auth/login", json={"identifier": "alice", "password": "ocean1234"})
    assert login.status_code == 401
    with SessionLocal() as db:
        from app.models import Batch, RefreshToken
        assert db.query(Image).filter(Image.id.in_(ids)).count() == 0
        assert db.query(Batch).count() == 0 and db.get(Image, kept) is not None
        assert db.query(RefreshToken).filter(RefreshToken.user_id == 1).count() == 0
    # the username is free again
    assert client.post(f"{API}/auth/register", json={"email": "alice@x.org", "username": "alice",
                                                    "password": "ocean1234"}).status_code == 201


def test_delete_account_rules(client):
    h = researcher(client)
    busy = upload(client, h).json()["id"]
    client.post(f"{API}/images/{busy}/process", headers=h)
    r = client.request("DELETE", f"{API}/auth/me", headers=h, json={"password": "ocean1234"})
    assert r.status_code == 409 and "still being processed" in r.json()["detail"]
    assert client.request("DELETE", f"{API}/auth/me", headers=guest(client), json={"password": "x"}).status_code == 403
    for _ in range(5):  # wrong guesses lock it like the login does
        client.request("DELETE", f"{API}/auth/me", headers=h, json={"password": "nope12345"})
    assert client.request("DELETE", f"{API}/auth/me", headers=h, json={"password": "ocean1234"}).status_code == 429


def test_history_species_report_csv(client, monkeypatch):
    from app import worker
    from tests.test_images import API, FakePredictor, guest, researcher, upload
    monkeypatch.setattr(worker, "get_predictor", lambda: FakePredictor())
    h = researcher(client)
    assert client.get(f"{API}/history/report.csv", headers=h).status_code == 404  # nothing yet
    for _ in range(2):
        i = upload(client, h).json()["id"]
        client.post(f"{API}/images/{i}/process", headers=h)
        worker.process_next()
    upload(client, h)  # never processed: not history, not in the report
    r = client.get(f"{API}/history/report.csv", headers=h)  # FR6.7
    lines = r.text.lstrip("\ufeff").strip().splitlines()
    assert r.status_code == 200 and len(lines) == 3 and "holothurian,echinus,scallop,starfish" in lines[0]
    assert client.get(f"{API}/history/report.csv", headers=guest(client)).status_code == 403
