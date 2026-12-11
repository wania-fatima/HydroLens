"""Species survey reports (Researchers): per-species counts for a batch or the whole history, as a
summary and as a CSV file that opens in Excel (one row per image)."""
import csv
import io
from collections import Counter
from datetime import datetime, timezone

from fastapi.responses import Response

from app.models import Image, ImageStatus
from app.schemas.inference import SPECIES

COLUMNS = ["image_id", "file_name", "batch", "status", "uploaded_at", "processed_at", "detections",
           *SPECIES, "avg_confidence", "processing_ms", "model_version", "error"]


def _aware(dt: datetime | None) -> str:
    if dt is None:
        return ""
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).isoformat(timespec="seconds")


def _cell(v) -> str:
    """Text cells that start like a formula are prefixed with ' so a spreadsheet shows them as text
    (a file named '=HYPERLINK(...).jpg' must not run as a formula)."""
    s = "" if v is None else str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


def species_counts(images: list[Image]) -> Counter:
    counts = Counter({name: 0 for name in SPECIES})
    for img in images:
        if img.status == ImageStatus.COMPLETED and img.result is not None:
            counts.update(d["class_name"] for d in img.result.detections)
    return counts


def summary(images: list[Image]) -> dict:
    """Totals for the report card: images done, detections, average confidence, count per species,
    and in how many images each species appears."""
    done = [i for i in images if i.status == ImageStatus.COMPLETED and i.result is not None]
    confs = [d["confidence"] for i in done for d in i.result.detections]
    present = Counter(name for i in done for name in {d["class_name"] for d in i.result.detections})
    counts = species_counts(images)
    return {
        "images_completed": len(done),
        "detections": len(confs),
        "avg_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "species": {name: counts[name] for name in SPECIES},
        "images_with_species": {name: present.get(name, 0) for name in SPECIES},
    }


def csv_response(images: list[Image], filename: str) -> Response:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(COLUMNS)
    for img in images:
        r = img.result if img.status == ImageStatus.COMPLETED else None
        per = Counter(d["class_name"] for d in r.detections) if r else Counter()
        w.writerow([img.id, _cell(img.original_filename), _cell(img.batch.name if img.batch else ""), img.status,
                    _aware(img.created_at), _aware(img.completed_at), r.num_detections if r else "",
                    *[per.get(name, 0) if r else "" for name in SPECIES],
                    "" if not r or r.avg_confidence is None else round(r.avg_confidence, 4),
                    round(r.processing_ms, 1) if r else "", r.model_version if r else "", _cell(img.error_message)])
    # BOM so Excel reads the file as UTF-8 (file names may contain non-ASCII characters)
    return Response("﻿" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})
