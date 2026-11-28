"""One-time local setup: create the app's database user and database from backend/.env.

Uses POSTGRES_ADMIN_PASSWORD from backend/.env if set, otherwise asks for it:

    cd backend
    .\\venv\\Scripts\\python scripts\\create_db.py
"""
import getpass
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

import psycopg2
from dotenv import dotenv_values
from psycopg2 import sql

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import get_settings  # noqa: E402

url = urlparse(get_settings().database_url)
if url.scheme.split("+")[0] != "postgresql":
    sys.exit(f"DATABASE_URL in .env is not PostgreSQL ({url.scheme}); nothing to do.")
app_user, app_pw, db_name = unquote(url.username), unquote(url.password or ""), url.path.lstrip("/")
host, port = url.hostname or "localhost", url.port or 5432

admin_pw = dotenv_values(Path(__file__).resolve().parent.parent / ".env").get("POSTGRES_ADMIN_PASSWORD") \
    or getpass.getpass("Password for the 'postgres' admin account (set during install): ")
try:
    conn = psycopg2.connect(host=host, port=port, user="postgres", password=admin_pw, dbname="postgres")
except psycopg2.OperationalError as e:
    sys.exit(f"Could not connect as postgres: {e}")
conn.autocommit = True
cur = conn.cursor()

cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (app_user,))
if cur.fetchone():
    cur.execute(sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD %s").format(sql.Identifier(app_user)), (app_pw,))
    print(f"User '{app_user}' already existed; password synced with .env")
else:
    cur.execute(sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD %s").format(sql.Identifier(app_user)), (app_pw,))
    print(f"Created user '{app_user}'")

cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
if cur.fetchone():
    print(f"Database '{db_name}' already exists")
else:
    cur.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(sql.Identifier(db_name), sql.Identifier(app_user)))
    print(f"Created database '{db_name}' owned by '{app_user}'")
conn.close()

# Check the app can actually log in with the .env credentials
psycopg2.connect(host=host, port=port, user=app_user, password=app_pw, dbname=db_name).close()
print("OK: the app can connect with the credentials in .env. Next: .\\venv\\Scripts\\alembic upgrade head")
