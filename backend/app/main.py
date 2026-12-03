from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import get_settings
from app.database import engine
from app.inference import get_predictor
from app import worker
from app.routers import auth, batches, history, images

settings = get_settings()



@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.start_worker:
        worker.start()
    yield
    worker.stop()


app = FastAPI(title=settings.app_name, version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth.router, prefix=settings.api_prefix)
app.include_router(images.router, prefix=settings.api_prefix)
app.include_router(batches.router, prefix=settings.api_prefix)
app.include_router(history.router, prefix=settings.api_prefix)

_FIELD_HINTS = {"email": "Please enter a valid email address."}


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    """One readable sentence in `detail` (USE-2); the raw list stays in `errors` for debugging."""
    first = exc.errors()[0] if exc.errors() else {}
    field = str(first.get("loc", ["", ""])[-1])
    msg = first.get("msg", "Invalid request.").removeprefix("Value error, ")
    if first.get("type") == "missing":
        msg = f"Please fill in the {field} field."
    elif field in _FIELD_HINTS and "valid" in msg.lower():
        msg = _FIELD_HINTS[field]
    return JSONResponse(status_code=422, content={"detail": msg, "errors": jsonable(exc.errors())})


def jsonable(errors):
    return [{k: (str(v) if k == "ctx" else v) for k, v in e.items() if k != "input"} for e in errors]


@app.get("/health")
@app.get(f"{settings.api_prefix}/health")
def health_check():
    db_ok = True
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "database": "ok" if db_ok else "unreachable",
        "model": get_predictor().version,
    }
