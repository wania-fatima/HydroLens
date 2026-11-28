# HydroLens

Unified underwater image enhancement and marine species detection (UniMamba model + web platform).
Final Year Project, BS Data Science, COMSATS University Islamabad.

## Layout

```
backend/   FastAPI + SQLAlchemy + Alembic (REST API, auth, uploads, queue)
frontend/  React 18 + Vite
ml/        hydrolens_ml package (datasets, models), scripts/, notebooks/ (Colab training)
docker/    Dockerfiles, nginx, docker-compose (PostgreSQL + backend + frontend)
docs/      api_contract.md (model <-> web contract)
```

## Local setup (Windows)

Prerequisites: Python 3.12, Node 22+, and **PostgreSQL 16** (`winget install PostgreSQL.PostgreSQL.16`)
or Docker Desktop.

```powershell
# Backend
cd backend
python -m venv venv; .\venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env          # then edit DATABASE_URL / JWT_SECRET
alembic upgrade head            # create tables
uvicorn app.main:app --reload   # http://localhost:8000/docs
pytest -q

# Frontend (new terminal)
cd frontend
npm install
npm run dev                     # http://localhost:5173  (proxies /api to :8000)

# ML (new terminal)
cd ml
python -m venv venv; .\venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.check_env
python -m scripts.prepare_data  # builds data/processed/ split + yaml files
python -m scripts.verify_data   # writes runs/data_preview.png
```

Datasets go in `ml/data/raw/` (`uieb/raw-890`, `uieb/reference-890`, `urpc2020/{train,valid,test}`,
`euvp/EUVP/Paired`). They are git-ignored.

## Training (GPU)

This laptop has no NVIDIA GPU, and `mamba-ssm` needs Linux + CUDA. Train on Google Colab with
`ml/notebooks/00_colab_setup.ipynb`. Code comes from this repo, data from `MyDrive/hydrolens/raw.zip`,
and checkpoints are saved to Drive. Put trained weights back in `ml/checkpoints/` to serve them.

## Docker

```powershell
docker compose -f docker/docker-compose.yml --env-file backend/.env up --build
# frontend http://localhost:3000, API http://localhost:8000
```
