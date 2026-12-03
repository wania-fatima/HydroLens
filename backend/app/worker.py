"""Processing queue (FR3.10, FR3.11, FR4.4, FR4.5, LI-8, REL-2, REL-4).

Images wait in the database with status "queued". One background thread takes them in the order
they were queued (FIFO) and runs the model on one image at a time. Because the queue lives in the
database, nothing is lost if the server restarts: images left "processing" by a crash go back to
the queue on startup.
"""
import logging
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image as PILImage
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app import storage
from app.config import get_settings
from app.database import SessionLocal
from app.inference import get_predictor
from app.models import Batch, Image, ImageStatus, Result
from app.schemas.inference import SPECIES

settings = get_settings()
log = logging.getLogger("hydrolens.worker")
_wake = threading.Event()
_stop = threading.Event()
_thread: threading.Thread | None = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def queue_position(db: Session, image: Image) -> int | None:
    """1 = next to be processed. None if the image is not waiting."""
    if image.status != ImageStatus.QUEUED or image.queued_at is None:
        return None
    ahead = db.scalar(select(func.count()).select_from(Image).where(
        Image.status == ImageStatus.QUEUED,
        (Image.queued_at < image.queued_at) | ((Image.queued_at == image.queued_at) & (Image.id < image.id))))
    return ahead + 1


def wake() -> None:
    """Tell the worker there is new work (it also checks every 2 s on its own)."""
    _wake.set()


def enqueue(db: Session, image: Image) -> None:
    image.status = ImageStatus.QUEUED
    image.queued_at = _now()
    db.commit()
    _wake.set()


def _run_model(image: Image) -> tuple[str, list[dict], float]:
    rgb = np.asarray(PILImage.open(storage.path(image.processed_path)).convert("RGB"))
    predictor = get_predictor()
    t0 = time.perf_counter()
    enhanced, raw = predictor.predict(rgb)
    ms = (time.perf_counter() - t0) * 1000
    key = storage.save_image("enhanced", PILImage.fromarray(enhanced), "PNG")  # FR7.2, CI-2: PNG
    dets = [{"class_id": d.class_id, "class_name": SPECIES[d.class_id], "confidence": round(float(d.confidence), 4),
             "bbox": {"x1": float(d.x1), "y1": float(d.y1), "x2": float(d.x2), "y2": float(d.y2)}} for d in raw]
    return key, dets, ms


def process_next() -> bool:
    """Process the oldest queued image. Returns False if the queue was empty."""
    with SessionLocal() as db:
        image = db.scalar(select(Image).where(Image.status == ImageStatus.QUEUED)
                          .order_by(Image.queued_at, Image.id).limit(1))
        if image is None:
            return False
        image.status, image.started_at = ImageStatus.PROCESSING, _now()
        db.commit()
        try:
            key, dets, ms = _run_model(image)
            confs = [d["confidence"] for d in dets]
            db.add(Result(image_id=image.id, enhanced_path=key, detections=dets, num_detections=len(dets),
                          avg_confidence=round(sum(confs) / len(confs), 4) if confs else None,  # FR2.7
                          processing_ms=round(ms, 1), model_version=get_predictor().version))
            image.status, image.completed_at = ImageStatus.COMPLETED, _now()
            db.commit()
        except Exception as e:  # REL-2: mark Failed, keep going with the next image
            db.rollback()
            log.exception("Processing failed for image_id=%s at %s", image.id, _now().isoformat())  # REL-4
            image = db.get(Image, image.id)
            image.status, image.completed_at = ImageStatus.FAILED, _now()
            image.error_message = "Processing failed. Please try again, or upload a different image."
            log.debug("error detail: %r", e)
            db.commit()
        return True


def regenerate_enhanced(db: Session, image: Image) -> str:
    """REL-5: rebuild an enhanced PNG whose cache expired, from the kept 1024 px input.

    The model is deterministic, so with the recorded model version the image is identical to the first
    one. The stored detections are the record and are never changed here.
    """
    key, _, _ = _run_model(image)
    version = get_predictor().version
    if version != image.result.model_version:
        log.warning("Regenerated image_id=%s with model %s (result was made with %s)",
                    image.id, version, image.result.model_version)
    image.result.enhanced_path = key
    db.commit()
    log.info("Retention: regenerated enhanced image for image_id=%s", image.id)
    return key


def cleanup_researcher_data(now: datetime | None = None) -> dict[str, int]:
    """Enforce the Researcher retention tiers of docs/data_retention.md. Every action is logged (REL-4).

    - whole history items older than history_retention_years are deleted;
    - enhanced PNGs not opened for enhanced_cache_days are deleted (rebuilt on demand, REL-5);
    - original uploads of processed images go after original_retention_days (the 1024 px input that
      the model used is kept), and uploads that were never processed are deleted entirely.
    Images that are queued or processing are never touched.
    """
    now = now or _now()
    busy = [ImageStatus.QUEUED, ImageStatus.PROCESSING]
    mine = (Image.user_id.is_not(None), Image.status.not_in(busy))
    counts = {"expired_items": 0, "enhanced_cache": 0, "originals": 0, "unprocessed_uploads": 0}
    with SessionLocal() as db:
        cutoff = now - timedelta(days=365 * settings.history_retention_years)
        for img in db.scalars(select(Image).where(*mine, Image.created_at < cutoff)).all():
            delete_image(db, img)
            log.info("Retention: deleted image_id=%s (older than %d years)", img.id, settings.history_retention_years)
            counts["expired_items"] += 1
        db.flush()  # the session does not autoflush: make the deletions visible to the next queries

        cutoff = now - timedelta(days=settings.enhanced_cache_days)
        for r in db.scalars(select(Result).join(Image).where(
                *mine, Result.enhanced_path.is_not(None),
                func.coalesce(Image.last_viewed_at, Image.completed_at, Image.created_at) < cutoff)).all():
            storage.delete(r.enhanced_path)
            r.enhanced_path = None
            log.info("Retention: enhanced cache expired for image_id=%s", r.image_id)
            counts["enhanced_cache"] += 1

        cutoff = now - timedelta(days=settings.original_retention_days)
        for img in db.scalars(select(Image).where(*mine, Image.created_at < cutoff,
                                                  Image.original_path.is_not(None))).all():
            if img.status == ImageStatus.UPLOADED:  # never processed: nothing in history to keep
                delete_image(db, img)
                counts["unprocessed_uploads"] += 1
                log.info("Retention: deleted unprocessed upload image_id=%s", img.id)
            else:
                storage.delete(img.original_path)
                img.original_path = None
                counts["originals"] += 1
                log.info("Retention: deleted original upload of image_id=%s", img.id)
        db.commit()
    return counts


def delete_image(db: Session, img: Image) -> None:
    """Remove an image, its result and all of its files (caller commits)."""
    storage.delete(img.original_path, img.processed_path, img.thumbnail_path,
                   img.result.enhanced_path if img.result else None)
    db.delete(img)


def cleanup_guest_data(now: datetime | None = None) -> int:
    """Delete Guest images (files, results, batches) older than guest_retention_hours (SEC-7).

    Images still queued or processing are left alone until they finish. Returns the number deleted.
    """
    cutoff = (now or _now()) - timedelta(hours=settings.guest_retention_hours)
    with SessionLocal() as db:
        old = db.scalars(select(Image).where(
            Image.guest_id.is_not(None), Image.created_at < cutoff,
            Image.status.not_in([ImageStatus.QUEUED, ImageStatus.PROCESSING]))).all()
        for img in old:
            delete_image(db, img)
        db.flush()
        empty = db.scalars(select(Batch).where(Batch.guest_id.is_not(None), Batch.created_at < cutoff,
                                               ~Batch.images.any())).all()
        for b in empty:
            db.delete(b)
        db.commit()
    if old:
        log.info("Retention: deleted %d guest image(s) older than %d h", len(old), settings.guest_retention_hours)
    return len(old)


def _loop() -> None:
    next_cleanup = 0.0
    while not _stop.is_set():
        try:
            while process_next():
                if _stop.is_set():
                    return
            if time.monotonic() >= next_cleanup:
                cleanup_guest_data()
                cleanup_researcher_data()
                next_cleanup = time.monotonic() + settings.cleanup_interval_minutes * 60
        except Exception:  # database briefly unavailable, etc.: retry shortly
            log.exception("Worker loop error")
        _wake.wait(timeout=2.0)
        _wake.clear()


def recover_interrupted() -> int:
    """Images left 'processing' by a crash or restart go back to the queue."""
    with SessionLocal() as db:
        n = db.execute(update(Image).where(Image.status == ImageStatus.PROCESSING)
                       .values(status=ImageStatus.QUEUED)).rowcount
        db.commit()
        return n


def start() -> None:
    global _thread
    if _thread and _thread.is_alive():
        return
    n = recover_interrupted()
    if n:
        log.warning("Re-queued %d image(s) interrupted by a restart", n)
    _stop.clear()
    _thread = threading.Thread(target=_loop, name="hydrolens-worker", daemon=True)
    _thread.start()


def stop() -> None:
    _stop.set()
    _wake.set()
