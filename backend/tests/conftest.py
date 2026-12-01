import os
import sys
from pathlib import Path

import pytest

# Tests always run against a throwaway SQLite DB, never the real PostgreSQL.
os.environ["DATABASE_URL"] = "sqlite:///./test_hydrolens.db"
os.environ["JWT_SECRET"] = "test-secret-not-for-production"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def fresh_db():
    """Empty tables for every test."""
    import app.models  # noqa: F401  (registers tables)
    from app.database import Base, engine

    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)
