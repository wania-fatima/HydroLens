"""Module 4: Batch Processing Manager (Mockup M4, FR4.1-FR4.6).

POST /batches              create a named batch                                     FR4.1
  ... then upload each image with POST /images (form field batch_id); each is validated
      separately and a rejected file never cancels the rest (FR4.1, FR4.2)
POST /batches/{id}/start   queue every uploaded image, in submission order           FR4.4
GET  /batches/{id}         live progress: counts, percent, queue table               FR4.3, FR4.4
GET  /batches              the caller's recent batches
Processing itself is the shared FIFO worker (one image at a time, failures isolated: FR4.5).
"""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import worker
from app.database import get_db
from app.deps import get_principal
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
    images: list[ImageOut] = []


def _owned(db: Session, batch_id: int, p: Principal) -> Batch:
    b = db.get(Batch, batch_id)
    if b is None or not ((p.user_id and b.user_id == p.user_id) or (p.guest_id and b.guest_id == p.guest_id)):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Batch not found.")
    return b


def _images(db: Session, b: Batch) -> list[Image]:
    return list(db.scalars(select(Image).where(Image.batch_id == b.id).order_by(Image.id)))


def batch_out(db: Session, b: Batch, with_images: bool = True) -> BatchOut:
    imgs = _images(db, b)
    counts = BatchCounts(total=len(imgs))
    for i in imgs:
        if hasattr(counts, i.status):
            setattr(counts, i.status, getattr(counts, i.status) + 1)
    finished = counts.completed + counts.failed
    pct = round(100 * finished / counts.total) if counts.total else 0
    return BatchOut(id=b.id, name=b.name, created_at=b.created_at, counts=counts, percent_complete=pct,
                    images=[image_out(db, i) for i in imgs] if with_images else [])


@router.post("", response_model=BatchOut, status_code=status.HTTP_201_CREATED)
def create(body: BatchCreate, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    b = Batch(name=body.name, user_id=p.user_id, guest_id=p.guest_id)
    db.add(b)
    db.commit()
    return batch_out(db, b)


@router.get("", response_model=list[BatchOut])
def list_batches(p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    cond = Batch.user_id == p.user_id if p.user_id else Batch.guest_id == p.guest_id
    rows = db.scalars(select(Batch).where(cond).order_by(Batch.created_at.desc(), Batch.id.desc()).limit(20))
    return [batch_out(db, b, with_images=False) for b in rows]


@router.post("/{batch_id}/start", response_model=BatchOut)
def start(batch_id: int, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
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
def get_batch(batch_id: int, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    return batch_out(db, _owned(db, batch_id, p))
