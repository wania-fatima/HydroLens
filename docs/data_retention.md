# Processing History: Data Retention Design

Answers the SRS committee question: *"How much history is saved for a Researcher, and how can
HydroLens keep history for 5 years or more?"*

## Short answer (for the committee)

HydroLens keeps a Researcher's processing history for **5 years by default** (configurable), at low
cost, by storing each result in **three tiers**:

1. **The record of the result** (file name, date, status, every detection with box/label/confidence,
   model version) plus a 256 px thumbnail is kept for the **whole retention period**. This is only
   about 20 KB per image.
2. **The processed input image** (1024 px, the exact image the model saw, FR3.5) is kept for the
   whole retention period as a compressed JPEG of about 250 KB. With it, any result can be rebuilt.
3. **Large files** are kept only while they are likely to be used: the enhanced PNG for 90 days
   and the original upload for 30 days. After that, opening an old history item **regenerates the
   enhanced image on demand** from tier 2, using the same recorded model version.

So a heavy user (20 images a day for 5 years, 36,500 images) needs about **10 GB**, instead of
about **180 GB** if every file were kept at full size. A daily clean-up job enforces the rules,
users can export or delete their own history at any time, and the storage layer can move to cloud
object storage with automatic archive tiers without changing the application.

## 1. What one processed image produces

| Item | Typical size | Needed for |
|---|---|---|
| Database row: image + result (file name, dates, status, detections JSON, metrics, model version) | ~2 KB | History list (FR6.1), JSON export (FR7.3) |
| Thumbnail, 256 px (FR3.6) | ~15–20 KB | History grid (FR6.2) |
| Processed input, 1024 px JPEG (FR3.5) | ~250 KB | Re-running the model; comparison viewer "original" (FR5.1) |
| Enhanced output, 1024 px PNG (FR7.2) | ~1.5 MB | Result view, PNG export |
| Original upload (≤ 10 MB, FR3.1) | ~3 MB on average | Only until processing is confirmed |

## 2. Retention tiers

| Tier | Contents | Kept for | Per image |
|---|---|---|---|
| **Record** | DB row + thumbnail | Full retention period (default 5 years) | ~20 KB |
| **Rebuild source** | Processed 1024 px JPEG | Full retention period | ~250 KB |
| **Hot cache** | Enhanced PNG | 90 days after last view, then regenerated on demand | ~1.5 MB |
| **Upload** | Original file | 30 days | ~3 MB |
| **Guest data** | Everything a Guest uploads | 24 hours (Guests have no history, FR1.5) | – |

Why regeneration is safe: the model is deterministic, and every result stores `model_version`.
Old model weights are kept, so a regenerated image is identical to the original one. If an old model
is ever retired, the history item says "re-processed with model vX" instead of silently changing.

## 3. Storage estimate (5 years)

| Researcher activity | Images in 5 years | With tiers | Keeping everything |
|---|---|---|---|
| Light: 5 images/day | 9,125 | ~2.5 GB | ~43 GB |
| Heavy: 20 images/day | 36,500 | ~10 GB | ~180 GB |

## 4. How it is enforced

- **Settings** (in `backend/.env`, no code change needed):
  `HISTORY_RETENTION_YEARS=5`, `ENHANCED_CACHE_DAYS=90`, `ORIGINAL_RETENTION_DAYS=30`,
  `GUEST_RETENTION_HOURS=24`, `USER_STORAGE_QUOTA_GB=10`.
- **Daily clean-up job** inside the backend: finds files past their tier limit, deletes them, marks the
  path columns empty, and logs every action with a timestamp and image ID (REL-4).
- **Quota**: each Researcher sees their storage use on the History screen; a warning appears at 80%.
- **User control**: delete single items, **export the whole history** as a ZIP (JSON + images), or
  delete the account, which removes all of the user's data.
- **Fast history over years**: index on `(user_id, created_at)` and page-by-page loading of the
  history grid, so a 5-year history opens as fast as a 1-week one. PostgreSQL handles millions of
  rows; yearly table partitioning is available if it ever grows much further.

## 5. Scaling to the cloud (no application change)

Files go through one storage interface. Today it writes to a Docker volume; in a cloud deployment it
points at S3-compatible object storage (AWS S3, Azure Blob, or self-hosted MinIO), whose **lifecycle
rules** move old files to cheaper classes automatically:

| File age | Storage class | Relative cost |
|---|---|---|
| 0–90 days | Standard | 1× |
| 90 days – 1 year | Infrequent access | ~0.5× |
| 1–5 years | Archive (e.g. Glacier) | ~0.1× |

## 6. Backups and reliability (REL-3)

- Nightly PostgreSQL dump, kept 30 days; weekly dump kept 6 months.
- File storage on a persistent Docker volume (or replicated cloud storage).
- Results survive restarts (REL-3) because they live in the database and the volume, not in memory.

## 7. Proposed SRS additions

| ID | Requirement |
|---|---|
| FR6.4 | The system shall keep a Researcher's processing history for a configurable period (default 5 years). |
| FR6.5 | The system shall let a Researcher delete history items and export the full history as a ZIP file. |
| FR6.6 | The system shall show each Researcher their storage use and warn at 80% of the quota. |
| REL-5 | Enhanced images older than the cache period shall be regenerated on demand, identical to the original result for the same model version. |
| SEC-7 | Guest uploads and results shall be deleted automatically 24 hours after upload. |
