import os
import sys
from pathlib import Path

import pytest

# Tests always run against a throwaway SQLite DB, never the real PostgreSQL.
os.environ["DATABASE_URL"] = "sqlite:///./test_hydrolens.db"
os.environ["JWT_SECRET"] = "test-secret-not-for-production"
os.environ["START_WORKER"] = "false"  # tests drive the queue with worker.process_next()
os.environ["STORAGE_DIR"] = str(Path(__file__).resolve().parent / ".test_storage")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def fresh_db():
    """Empty tables for every test."""
    import app.models  # noqa: F401  (registers tables)
    from app.database import Base, engine

    from app.routers.auth import account_limiter, ip_limiter

    import shutil

    shutil.rmtree(os.environ["STORAGE_DIR"], ignore_errors=True)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    account_limiter.clear()
    ip_limiter.clear()
    yield


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)
