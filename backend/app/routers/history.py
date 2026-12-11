"""Module 7: Processing History and Archive (Mockup M6, FR6.1-FR6.3) + retention (docs/data_retention.md).

GET    /history              the caller's processed images, newest first, page by page    FR6.1, FR6.2
                             ?page=1&page_size=24&status=all|completed|failed|in_progress&q=reef
GET    /history/usage        storage used, the quota, and the retention rules             FR6.6
DELETE /history/{id}         delete one item and all of its files                         FR6.5
GET    /history/export       the whole history as a ZIP (JSON + images); ?ids=1,2 for some   FR6.5
POST   /history/delete       delete several items at once {"ids": [...]}                  FR6.5
GET    /history/stats        totals, detections per species, images per day (Dashboard)
GET    /history/report.csv   species survey report of the whole history, one row per image   FR6.7
Opening an item (FR6.3) uses the existing result endpoints: GET /images/{id} and its files.

Researchers only: Guests have no history (FR1.5) and get 403. Each user sees only their own items;
anyone else's id gives 404 (SEC-1).
"""
import json
import os
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from math import ceil

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload
from starlette.background import BackgroundTask

from app import reports, storage, worker
from app.config import get_settings
from app.database import get_db
from app.deps import require_researcher
from app.models import Image, ImageStatus, Result, User
from app.schemas.inference import SPECIES
from app.routers.images import _aware, _owned, _url, download_name, export_payload
from app.security import Principal

router = APIRouter(prefix="/history", tags=["history"])
settings = get_settings()

# "uploaded" images were never sent for processing, so they are not history (FR6.1: "processed")
IN_HISTORY = (ImageStatus.QUEUED, ImageStatus.PROCESSING, ImageStatus.COMPLETED, ImageStatus.FAILED)
FILTERS = {
    "all": IN_HISTORY,
    "completed": (ImageStatus.COMPLETED,),
    "failed": (ImageStatus.FAILED,),
    "in_progress": (ImageStatus.QUEUED, ImageStatus.PROCESSING),
}


class HistoryItem(BaseModel):
    id: int
    file_name: str
    status: str
    created_at: datetime
    processed_at: datetime | None
    num_detections: int | None  # None until completed
    avg_confidence: float | None
    species: dict[str, int]  # detections per species, e.g. {"echinus": 3}
    model_version: str | None
    batch_name: str | None
    error_message: str | None
    thumbnail_url: str
    enhanced_cached: bool  # False: the PNG is rebuilt when the item is opened (REL-5)


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int
    page: int
    page_size: int
    pages: int


class Usage(BaseModel):
    images: int
    used_bytes: int
    quota_bytes: int
    percent: float
    warning: bool  # at storage_warning_percent of the quota (FR6.6)
    retention_years: int
    enhanced_cache_days: int
    original_retention_days: int


def _item(img: Image) -> HistoryItem:
    r = img.result if img.status == ImageStatus.COMPLETED else None
    return HistoryItem(
        id=img.id, file_name=img.original_filename, status=img.status, created_at=img.created_at,
        processed_at=img.completed_at, num_detections=r.num_detections if r else None,
        avg_confidence=r.avg_confidence if r else None,
        species=dict(Counter(d["class_name"] for d in r.detections)) if r else {},
        model_version=r.model_version if r else None, batch_name=img.batch.name if img.batch else None,
        error_message=img.error_message, thumbnail_url=_url(img.id, "thumbnail"),
        enhanced_cached=bool(r and r.enhanced_path and storage.path(r.enhanced_path).exists()),
    )


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@router.get("", response_model=HistoryPage)
def list_history(page: int = Query(1, ge=1), page_size: int = Query(24, ge=1, le=60),
                 status_filter: str = Query("all", alias="status", pattern="^(all|completed|failed|in_progress)$"),
                 q: str = Query("", max_length=100),
                 p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    where = [Image.user_id == p.user_id, Image.status.in_(FILTERS[status_filter])]
    if q.strip():
        where.append(Image.original_filename.ilike(f"%{_escape_like(q.strip())}%", escape="\\"))
    total = db.scalar(select(func.count()).select_from(Image).where(*where))
    rows = db.scalars(select(Image).where(*where).options(selectinload(Image.result), selectinload(Image.batch))
                      .order_by(Image.created_at.desc(), Image.id.desc())
                      .offset((page - 1) * page_size).limit(page_size)).all()
    return HistoryPage(items=[_item(i) for i in rows], total=total, page=page, page_size=page_size,
                       pages=max(1, ceil(total / page_size)))


@router.get("/usage", response_model=Usage)
def usage(p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    imgs = db.scalars(select(Image).where(Image.user_id == p.user_id).options(selectinload(Image.result))).all()
    used = sum(storage.size(i.original_path) + storage.size(i.processed_path) + storage.size(i.thumbnail_path)
               + (storage.size(i.result.enhanced_path) if i.result else 0) for i in imgs)
    quota = int(settings.user_storage_quota_gb * 1024 ** 3)
    pct = round(100 * used / quota, 2) if quota else 0.0
    return Usage(images=sum(i.status in IN_HISTORY for i in imgs), used_bytes=used, quota_bytes=quota,
                 percent=pct, warning=pct >= settings.storage_warning_percent,
                 retention_years=settings.history_retention_years,
                 enhanced_cache_days=settings.enhanced_cache_days,
                 original_retention_days=settings.original_retention_days)


class Stats(BaseModel):
    processed: int  # every image sent for processing
    completed: int
    failed: int
    detections: int
    avg_confidence: float | None
    species: dict[str, int]  # all four species, zeros included, in the fixed order
    daily: list[dict]  # [{"date": "2026-12-03", "count": 2}] for the last `days` days, oldest first
    days: int


@router.get("/stats", response_model=Stats)
def stats(days: int = Query(30, ge=7, le=365), p: Principal = Depends(require_researcher),
          db: Session = Depends(get_db)):
    """What the Researcher Dashboard shows. Counts by status in SQL; detections per species from the
    stored results; the day histogram in UTC days."""
    mine = (Image.user_id == p.user_id, Image.status.in_(IN_HISTORY))
    by_status = dict(db.execute(select(Image.status, func.count()).where(*mine).group_by(Image.status)).all())
    species = Counter({name: 0 for name in SPECIES})
    n_det, conf_sum = 0, 0.0
    for dets in db.scalars(select(Result.detections).join(Image).where(Image.user_id == p.user_id)):
        for d in dets:
            species[d["class_name"]] += 1
            conf_sum += d["confidence"]
            n_det += 1
    today = datetime.now(timezone.utc).date()
    first = today - timedelta(days=days - 1)
    per_day = Counter(_aware(t).date() for t in db.scalars(select(Image.created_at).where(
        *mine, Image.created_at >= datetime(first.year, first.month, first.day, tzinfo=timezone.utc))))
    daily = [{"date": (first + timedelta(i)).isoformat(), "count": per_day.get(first + timedelta(i), 0)}
             for i in range(days)]
    return Stats(processed=sum(by_status.values()), completed=by_status.get(ImageStatus.COMPLETED, 0),
                 failed=by_status.get(ImageStatus.FAILED, 0), detections=n_det,
                 avg_confidence=round(conf_sum / n_det, 4) if n_det else None,
                 species={name: species[name] for name in SPECIES}, daily=daily, days=days)


class BulkDelete(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=500)


class BulkResult(BaseModel):
    deleted: list[int]
    skipped: list[dict]  # [{"id": 3, "reason": "..."}]


@router.post("/delete", response_model=BulkResult)
def delete_many(body: BulkDelete, p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    """Delete several items. Items that are not the caller's look the same as missing ones (SEC-1);
    items still in the queue are skipped with a reason. One bad id never blocks the others."""
    deleted, skipped = [], []
    for image_id in dict.fromkeys(body.ids):  # unique, order kept
        img = db.get(Image, image_id)
        if img is None or img.user_id != p.user_id:
            skipped.append({"id": image_id, "reason": "Not found."})
        elif img.status in (ImageStatus.QUEUED, ImageStatus.PROCESSING):
            skipped.append({"id": image_id, "reason": "Still in the processing queue."})
        else:
            worker.delete_image(db, img)
            deleted.append(image_id)
    db.commit()
    if deleted:
        worker.log.info("History: user_id=%s deleted %d image(s): %s", p.user_id, len(deleted), deleted)
    return BulkResult(deleted=deleted, skipped=skipped)


@router.delete("/{image_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_item(image_id: int, p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    img = _owned(db, image_id, p)
    if img.status in (ImageStatus.QUEUED, ImageStatus.PROCESSING):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            detail="This image is still in the processing queue. Delete it after it has finished.")
    worker.delete_image(db, img)
    db.commit()
    worker.log.info("History: user_id=%s deleted image_id=%s", p.user_id, image_id)  # REL-4
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/report.csv")
def report_csv(p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    """The whole history as a species survey table (FR6.7), oldest first, for Excel or R."""
    imgs = db.scalars(select(Image).where(Image.user_id == p.user_id, Image.status.in_(IN_HISTORY))
                      .options(selectinload(Image.result), selectinload(Image.batch))
                      .order_by(Image.created_at, Image.id)).all()
    if not imgs:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="There is nothing in your history to report yet.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return reports.csv_response(list(imgs), f"hydrolens_species_report_{stamp}.csv")


@router.get("/export", response_class=FileResponse)
def export_all(ids: str | None = Query(None, pattern=r"^\d+(,\d+)*$", max_length=5000,
                                       description="comma-separated ids; leave out for the whole history"),
               p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    """ZIP: history.json (every item, with detections) and, per completed item, the 1024 px input, the
    enhanced PNG if it is still cached, and the item's detections JSON. Only the caller's items are ever
    included, whatever ids are asked for (SEC-1)."""
    user = db.get(User, p.user_id)
    where = [Image.user_id == p.user_id, Image.status.in_(IN_HISTORY)]
    if ids:
        where.append(Image.id.in_({int(i) for i in ids.split(",")}))
    imgs = db.scalars(select(Image).where(*where)
                      .options(selectinload(Image.result)).order_by(Image.created_at.desc(), Image.id.desc())).all()
    if not imgs:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="There is nothing in your history to export.")
    fd, tmp = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    items = []
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for img in imgs:
            folder = f"images/{img.id}_{download_name(img, '')}".rstrip("_")
            if img.status == ImageStatus.COMPLETED and img.result is not None:
                entry = export_payload(img)
                files = {}
                for name, key in (("input.jpg", img.processed_path), ("enhanced.png", img.result.enhanced_path)):
                    if key and storage.path(key).exists():
                        z.write(storage.path(key), f"{folder}/{name}", compress_type=zipfile.ZIP_STORED)
                        files[name.split(".")[0]] = f"{folder}/{name}"
                z.writestr(f"{folder}/detections.json", json.dumps(entry, indent=2))
                files["detections"] = f"{folder}/detections.json"
                entry["files"] = files
            else:
                entry = {"image": {"id": img.id, "file_name": img.original_filename,
                                   "uploaded_at": _aware(img.created_at).isoformat()},
                         "status": img.status, "error": img.error_message}
            items.append(entry)
        z.writestr("history.json", json.dumps({
            "format": "hydrolens-history/1", "user": user.username,
            "exported_at": datetime.now(timezone.utc).isoformat(), "count": len(items),
            "note": "enhanced.png is missing for items whose enhanced cache expired; open the item in "
                    "HydroLens to rebuild it.", "items": items}, indent=2))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    name = f"hydrolens_history_{stamp}.zip" if not ids else f"hydrolens_selection_{stamp}.zip"
    return FileResponse(tmp, media_type="application/zip", filename=name,
                        background=BackgroundTask(os.unlink, tmp))
