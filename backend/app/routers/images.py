"""Module 2: Image Upload and Validation (Mockup M3, FR3.1-FR3.12) + result retrieval.

POST   /images                  upload one image (multipart "file", optional "batch_id")  FR3.1-FR3.9, FR4.1
POST   /images/{id}/process     queue it for the model                        FR3.10, FR4.4
GET    /images/{id}             status, queue position, and the result        FR3.11, FR3.12
DELETE /images/{id}             remove an upload that was not processed       FR3.8
GET    /images/{id}/original    processed input image (1024 px)               FR5.1
GET    /images/{id}/enhanced    enhanced PNG (rebuilt if its cache expired)   FR7.2, REL-5
GET    /images/{id}/thumbnail   256 px thumbnail                              FR3.6
GET    /images/{id}/export      detection results as a JSON file              FR7.3
GET    /uploads/quota           Guest uploads left this hour                  FR3.9

Every image belongs to one Researcher or one Guest session; any other caller gets 404 (SEC-1).
"""
import re
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app import storage, worker
from app.config import get_settings
from app.database import get_db
from app.deps import get_principal
from app.imaging import EXTENSIONS, InvalidImage, preprocess, validate_upload
from app.models import Batch, Image, ImageStatus
from app.routers.auth import client_ip
from app.schemas.images import ImageOut, QuotaOut
from app.schemas.inference import BBox, Detection, InferenceResult
from app.security import Principal

router = APIRouter(tags=["images"])
settings = get_settings()
P = settings.api_prefix
HOUR = timedelta(hours=1)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------- ownership (SEC-1)
def _owned(db: Session, image_id: int, p: Principal) -> Image:
    img = db.get(Image, image_id)
    mine = img is not None and (
        (p.user_id is not None and img.user_id == p.user_id) or (p.guest_id is not None and img.guest_id == p.guest_id))
    if not mine:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Image not found.")
    return img


# ---------------------------------------------------------------- guest quota (FR3.9, SEC-5)
def guest_quota(db: Session, p: Principal, ip: str) -> QuotaOut:
    """Counted per guest session AND per IP, so starting a new guest session does not reset it."""
    if not p.is_guest:
        return QuotaOut(unlimited=True)
    since = _now() - HOUR
    recent = db.scalars(select(Image.created_at).where(
        Image.user_id.is_(None), Image.created_at >= since,
        or_(Image.guest_id == p.guest_id, Image.client_ip == ip)).order_by(Image.created_at)).all()
    by_guest = db.scalar(select(func.count()).select_from(Image).where(
        Image.guest_id == p.guest_id, Image.created_at >= since))
    by_ip = db.scalar(select(func.count()).select_from(Image).where(
        Image.user_id.is_(None), Image.client_ip == ip, Image.created_at >= since))
    used = max(by_guest, by_ip)
    limit = settings.guest_uploads_per_hour
    resets = None
    if recent:
        resets = max(0, int((_aware(recent[0]) + HOUR - _now()).total_seconds()) + 1)
    return QuotaOut(unlimited=False, limit=limit, used=used, remaining=max(0, limit - used), resets_in_seconds=resets)


# ---------------------------------------------------------------- serialisation
def _url(image_id: int, kind: str) -> str:
    return f"{P}/images/{image_id}/{kind}"


def image_out(db: Session, img: Image) -> ImageOut:
    result = None
    if img.status == ImageStatus.COMPLETED and img.result is not None:
        r = img.result
        dets = [Detection(class_id=d["class_id"], class_name=d["class_name"], confidence=d["confidence"],
                          bbox=BBox(**d["bbox"])) for d in r.detections]
        result = InferenceResult(image_id=img.id, width=img.width, height=img.height,
                                 original_image_url=_url(img.id, "original"), enhanced_image_url=_url(img.id, "enhanced"),
                                 detections=dets, num_detections=r.num_detections, avg_confidence=r.avg_confidence,
                                 processing_ms=r.processing_ms, model_version=r.model_version)
    return ImageOut(id=img.id, original_filename=img.original_filename, status=img.status, width=img.width,
                    height=img.height, created_at=img.created_at, queue_position=worker.queue_position(db, img),
                    error_message=img.error_message, thumbnail_url=_url(img.id, "thumbnail"), result=result)


# ---------------------------------------------------------------- endpoints
@router.get("/uploads/quota", response_model=QuotaOut)
def quota(request: Request, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    return guest_quota(db, p, client_ip(request))


@router.post("/images", response_model=ImageOut, status_code=status.HTTP_201_CREATED)
async def upload(request: Request, file: UploadFile = File(...), batch_id: int | None = Form(default=None),
                 p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    ip = client_ip(request)
    if batch_id is not None:
        batch = db.get(Batch, batch_id)
        if batch is None or not ((p.user_id and batch.user_id == p.user_id) or (p.guest_id and batch.guest_id == p.guest_id)):
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Batch not found.")
    q = guest_quota(db, p, ip)
    if not q.unlimited and q.remaining <= 0:
        mins = max(1, round((q.resets_in_seconds or 3600) / 60))
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Guest limit reached: {q.limit} uploads per hour. Try again in {mins} min, "
                   "or create a free account for unlimited uploads.",
            headers={"Retry-After": str(q.resets_in_seconds or 3600)})

    name = (file.filename or "image")[-255:]
    data = await file.read(settings.max_upload_bytes + 1)  # never read more than the limit + 1 byte
    try:
        valid = validate_upload(data, file.content_type, name)
        prepared = preprocess(data)
    except InvalidImage as e:
        raise HTTPException(422, detail=str(e)) from None

    original = storage.save_bytes("originals", data, EXTENSIONS[valid.mime])
    processed = storage.save_image("processed", prepared.processed, "JPEG")
    thumb = storage.save_image("thumbnails", prepared.thumbnail, "JPEG")
    img = Image(user_id=p.user_id, guest_id=p.guest_id, client_ip=ip, original_filename=name,
                original_path=original, processed_path=processed, thumbnail_path=thumb,
                width=prepared.processed.width, height=prepared.processed.height, status=ImageStatus.UPLOADED,
                batch_id=batch_id)
    db.add(img)
    db.commit()
    return image_out(db, img)


@router.post("/images/{image_id}/process", response_model=ImageOut, status_code=status.HTTP_202_ACCEPTED)
def process(image_id: int, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    img = _owned(db, image_id, p)
    if img.status in (ImageStatus.QUEUED, ImageStatus.PROCESSING, ImageStatus.COMPLETED):
        return image_out(db, img)  # already done or on its way: idempotent
    if img.status == ImageStatus.FAILED:  # retry
        img.error_message = None
    worker.enqueue(db, img)
    return image_out(db, img)


@router.get("/images/{image_id}", response_model=ImageOut)
def get_image(image_id: int, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    return image_out(db, _owned(db, image_id, p))


@router.delete("/images/{image_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove(image_id: int, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    img = _owned(db, image_id, p)
    if img.status in (ImageStatus.PROCESSING, ImageStatus.COMPLETED):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            detail="This image is already being processed or finished, so it cannot be cancelled.")
    storage.delete(img.original_path, img.processed_path, img.thumbnail_path)
    db.delete(img)  # an upload that was never processed does not count toward the Guest limit (FR3.8)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def export_payload(img: Image) -> dict:
    """FR7.3: image metadata + detection array. Boxes are pixels in the processed image."""
    r = img.result
    return {
        "format": "hydrolens-result/1",
        "image": {"id": img.id, "file_name": img.original_filename, "width": img.width, "height": img.height,
                  "uploaded_at": _aware(img.created_at).isoformat(),
                  "processed_at": _aware(img.completed_at).isoformat() if img.completed_at else None},
        "model": {"version": r.model_version, "processing_ms": r.processing_ms},
        "summary": {"num_detections": r.num_detections, "avg_confidence": r.avg_confidence},
        "bbox_format": "x1, y1, x2, y2 in pixels of the processed image (longest side 1024)",
        "detections": r.detections,
    }


def download_name(img: Image, suffix: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", img.original_filename.rsplit(".", 1)[0])[:80] or "image"
    return f"{stem}_{suffix}"


@router.get("/images/{image_id}/export")
def export_json(image_id: int, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    img = _owned(db, image_id, p)
    if img.result is None:
        raise HTTPException(status.HTTP_409_CONFLICT, detail="This image has not been processed yet, so there is nothing to export.")
    name = download_name(img, "detections.json")
    return JSONResponse(export_payload(img), headers={"Content-Disposition": f'attachment; filename="{name}"'})


_FILES = {"original": ("processed_path", "image/jpeg"), "thumbnail": ("thumbnail_path", "image/jpeg")}


@router.get("/images/{image_id}/{kind}", response_class=FileResponse)
def image_file(image_id: int, kind: str, p: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    img = _owned(db, image_id, p)
    if kind == "enhanced":
        if img.result is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="This image has not been processed yet.")
        key, media = img.result.enhanced_path, "image/png"
        if not (key and storage.path(key).exists()):  # cache expired (docs/data_retention.md): rebuild
            if not (img.processed_path and storage.path(img.processed_path).exists()):
                raise HTTPException(status.HTTP_404_NOT_FOUND, detail="File no longer available.")
            try:
                key = worker.regenerate_enhanced(db, img)
            except Exception:
                worker.log.exception("Regenerating image_id=%s failed", img.id)
                raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                    detail="The enhanced image is being rebuilt from your history but that failed. "
                                           "Please try again in a moment.") from None
        img.last_viewed_at = _now()  # keeps it in the enhanced cache for another ENHANCED_CACHE_DAYS
        db.commit()
    elif kind in _FILES:
        attr, media = _FILES[kind]
        key = getattr(img, attr)
    else:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Not found.")
    path = storage.path(key) if key else None
    if path is None or not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="File no longer available.")
    headers = {"Cache-Control": "private, max-age=3600"}
    if kind == "enhanced":  # FR7.2: one-click PNG download keeps a meaningful file name
        headers["Content-Disposition"] = f'inline; filename="{download_name(img, "enhanced.png")}"'
    return FileResponse(path, media_type=media, headers=headers)
