import os
import sys
from pathlib import Path

# Tests always run against a throwaway SQLite DB, never the real PostgreSQL.
os.environ["DATABASE_URL"] = "sqlite:///./test_hydrolens.db"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
