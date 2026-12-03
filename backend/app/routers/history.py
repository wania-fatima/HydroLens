"""Module 7: Processing History and Archive (Mockup M6, FR6.1-FR6.3) + retention (docs/data_retention.md).

GET    /history              the caller's processed images, newest first, page by page    FR6.1, FR6.2
                             ?page=1&page_size=24&status=all|completed|failed|in_progress&q=reef
GET    /history/usage        storage used, the quota, and the retention rules             FR6.6
DELETE /history/{id}         delete one item and all of its files                         FR6.5
GET    /history/export       the whole history as a ZIP (JSON + images)                   FR6.5
Opening an item (FR6.3) uses the existing result endpoints: GET /images/{id} and its files.

Researchers only: Guests have no history (FR1.5) and get 403. Each user sees only their own items;
anyone else's id gives 404 (SEC-1).
"""
import json
import os
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from math import ceil

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload
from starlette.background import BackgroundTask

from app import storage, worker
from app.config import get_settings
from app.database import get_db
from app.deps import require_researcher
from app.models import Image, ImageStatus, User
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


@router.get("/export", response_class=FileResponse)
def export_all(p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    """ZIP: history.json (every item, with detections) and, per completed item, the 1024 px input, the
    enhanced PNG if it is still cached, and the item's detections JSON."""
    user = db.get(User, p.user_id)
    imgs = db.scalars(select(Image).where(Image.user_id == p.user_id, Image.status.in_(IN_HISTORY))
                      .options(selectinload(Image.result)).order_by(Image.created_at.desc(), Image.id.desc())).all()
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
    return FileResponse(tmp, media_type="application/zip", filename=f"hydrolens_history_{stamp}.zip",
                        background=BackgroundTask(os.unlink, tmp))
