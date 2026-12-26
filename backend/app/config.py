"""Application settings, loaded from environment variables / backend/.env.

Every limit that the SRS fixes (token lifetimes, upload size, Guest quota,
resize target) lives here so it is defined in exactly one place.
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    app_name: str = "HydroLens API"
    api_prefix: str = "/api/v1"

    # Database (PostgreSQL in production; sqlite:/// works for local checks/tests)
    database_url: str = "sqlite:///./hydrolens_dev.db"

    # Auth (FR1.2, FR1.6)
    jwt_secret: str = "change-me"
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 15
    refresh_token_days: int = 7
    guest_token_hours: int = 24  # a Guest session (FR1.3) has no refresh token
    # Refresh token lives in an httpOnly cookie (page scripts cannot read it). Set COOKIE_SECURE=true
    # when served over HTTPS (SEC-6) so the browser only sends it on encrypted connections.
    cookie_secure: bool = False
    refresh_cookie_name: str = "hl_refresh"

    # Password-guessing protection on /auth/login
    login_max_failures: int = 5  # per account, within the window
    login_ip_max_failures: int = 20  # per client IP, within the window
    login_window_minutes: int = 15
    login_lockout_minutes: int = 5

    # Upload rules (FR3.1, FR3.5, FR3.6, FR3.9)
    max_upload_mb: int = 10
    allowed_mime_types: tuple[str, ...] = ("image/jpeg", "image/png")
    process_max_side: int = 1024
    thumbnail_size: int = 256
    guest_uploads_per_hour: int = 10

    # Background processing thread (tests switch it off and call worker.process_next() directly)
    start_worker: bool = True

    # Data retention (docs/data_retention.md). Guests have no history, so their data is deleted (SEC-7).
    guest_retention_hours: int = 24
    cleanup_interval_minutes: int = 10
    # Researcher history tiers: the record + 1024 px input are kept for the whole period, the enhanced
    # PNG while it is being used (then rebuilt on demand, REL-5), the original upload for a month.
    history_retention_years: int = 5
    enhanced_cache_days: int = 90  # counted from the last time the enhanced image was opened
    original_retention_days: int = 30
    user_storage_quota_gb: float = 10
    storage_warning_percent: int = 80

    # Storage for originals, enhanced outputs and thumbnails
    storage_dir: Path = BACKEND_DIR / "storage"

    # Model serving: "stub" (gray-world placeholder, no detections) or "unimamba" (the trained model;
    # checkpoint defaults to backend/models/unimamba_best.pt). SI-5: no YOLO at run time.
    model_backend: str = "stub"
    model_checkpoint: str | None = None
    model_device: str = "cpu"
    model_conf: float = 0.25  # detections below this confidence are dropped

    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
