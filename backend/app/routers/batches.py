"""Module 4: Batch Processing Manager (Mockup M4, FR4.1-FR4.6).

POST /batches              create a named batch                                     FR4.1
  ... then upload each image with POST /images (form field batch_id); each is validated
      separately and a rejected file never cancels the rest (FR4.1, FR4.2)
POST /batches/{id}/start   queue every uploaded image, in submission order           FR4.4
GET  /batches/{id}         live progress: counts, percent, queue table               FR4.3, FR4.4
GET  /batches              the caller's recent batches
GET  /batches/{id}/report.csv  species survey report, one row per image              FR4.7
Processing itself is the shared FIFO worker (one image at a time, failures isolated: FR4.5).

Researchers only (FR4.1): batch processing is survey work, so Guests get single-image processing and a
403 that asks them to register. Each batch carries a species summary (FR4.7).
"""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app import reports, worker
from app.database import get_db
from app.deps import require_researcher
from app.models import Batch, Image, ImageStatus
from app.routers.images import image_out
from app.schemas.images import ImageOut
from app.security import Principal

router = APIRouter(prefix="/batches", tags=["batches"])


class BatchCreate(BaseModel):
    name: str = Field(max_length=120)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("Please give the batch a name, e.g. 'Reef survey, 12 May'.")
        return v


class BatchCounts(BaseModel):
    total: int = 0
    uploaded: int = 0  # not started yet
    queued: int = 0
    processing: int = 0
    completed: int = 0
    failed: int = 0


class BatchOut(BaseModel):
    id: int
    name: str
    created_at: datetime
    counts: BatchCounts
    percent_complete: int  # finished (completed + failed) / total
    summary: dict  # species survey summary of the completed images (FR4.7, reports.summary)
    images: list[ImageOut] = []


def _owned(db: Session, batch_id: int, p: Principal) -> Batch:
    b = db.get(Batch, batch_id)
    if b is None or not ((p.user_id and b.user_id == p.user_id) or (p.guest_id and b.guest_id == p.guest_id)):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Batch not found.")
    return b


def _images(db: Session, b: Batch) -> list[Image]:
    return list(db.scalars(select(Image).where(Image.batch_id == b.id).options(selectinload(Image.result))
                           .order_by(Image.id)))


def batch_out(db: Session, b: Batch, with_images: bool = True) -> BatchOut:
    imgs = _images(db, b)
    counts = BatchCounts(total=len(imgs))
    for i in imgs:
        if hasattr(counts, i.status):
            setattr(counts, i.status, getattr(counts, i.status) + 1)
    finished = counts.completed + counts.failed
    pct = round(100 * finished / counts.total) if counts.total else 0
    return BatchOut(id=b.id, name=b.name, created_at=b.created_at, counts=counts, percent_complete=pct,
                    summary=reports.summary(imgs), images=[image_out(db, i) for i in imgs] if with_images else [])


@router.post("", response_model=BatchOut, status_code=status.HTTP_201_CREATED)
def create(body: BatchCreate, p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    b = Batch(name=body.name, user_id=p.user_id, guest_id=p.guest_id)
    db.add(b)
    db.commit()
    return batch_out(db, b)


@router.get("", response_model=list[BatchOut])
def list_batches(p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    cond = Batch.user_id == p.user_id if p.user_id else Batch.guest_id == p.guest_id
    rows = db.scalars(select(Batch).where(cond).order_by(Batch.created_at.desc(), Batch.id.desc()).limit(20))
    return [batch_out(db, b, with_images=False) for b in rows]


@router.post("/{batch_id}/start", response_model=BatchOut)
def start(batch_id: int, p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    b = _owned(db, batch_id, p)
    waiting = [i for i in _images(db, b) if i.status == ImageStatus.UPLOADED]
    if not waiting and not any(i.status in (ImageStatus.QUEUED, ImageStatus.PROCESSING) for i in _images(db, b)):
        raise HTTPException(status.HTTP_409_CONFLICT, detail="This batch has no images to process. Please add images first.")
    now = datetime.now(timezone.utc)
    for i in waiting:  # same timestamp, so the queue orders them by id = submission order (FR4.4)
        i.status, i.queued_at = ImageStatus.QUEUED, now
    db.commit()
    worker.wake()
    return batch_out(db, b)


@router.get("/{batch_id}", response_model=BatchOut)
def get_batch(batch_id: int, p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    return batch_out(db, _owned(db, batch_id, p))


@router.get("/{batch_id}/report.csv")
def report_csv(batch_id: int, p: Principal = Depends(require_researcher), db: Session = Depends(get_db)):
    """One row per image: status, detections per species, confidence, time and model version (FR4.7)."""
    b = _owned(db, batch_id, p)
    safe = "".join(c if c.isalnum() else "_" for c in b.name).strip("_")[:60] or f"batch_{b.id}"
    return reports.csv_response(_images(db, b), f"hydrolens_{safe}_species.csv")
