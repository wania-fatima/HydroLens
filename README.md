# HydroLens

[![CI](https://github.com/wania-fatima/HydroLens/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/wania-fatima/HydroLens/actions/workflows/ci.yml)

Unified underwater image enhancement and marine species detection (UniMamba model + web platform).
Final Year Project, BS Data Science, COMSATS University Islamabad.

## Layout

```
backend/   FastAPI + SQLAlchemy + Alembic (REST API, auth, uploads, queue)
frontend/  React 18 + Vite
ml/        hydrolens_ml package (datasets, models), scripts/, notebooks/ (Colab training)
docker/    Dockerfiles, nginx, docker-compose (PostgreSQL + backend + frontend)
docs/      deployment_guide.md, api_contract.md, data_retention.md, failure_cases.md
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

This laptop has no NVIDIA GPU, so training runs on Google Colab (T4). Code comes from this repo, data
from `MyDrive/hydrolens/raw.zip`, and every run saves to `MyDrive/hydrolens/runs/` and resumes after a
disconnect. Mamba is implemented in pure PyTorch (`hydrolens_ml/models/backbone/mamba.py`), so
`mamba-ssm` is optional. Put trained weights back in `ml/checkpoints/` to serve them.

| Notebook | Purpose |
|---|---|
| `ml/notebooks/00_colab_setup.ipynb` | Environment + data check |
| `ml/notebooks/01_baselines.ipynb` | Phase 1: FUnIE-GAN and YOLOv8 baselines, test-set scores |

Evaluation protocol (same for every model, so results are comparable):

| Task | Train | Model selection | Test (reported) | Metrics |
|---|---|---|---|---|
| Enhancement | EUVP paired + UIEB train (720) | UIEB val (80) | UIEB test (90) | PSNR, SSIM, UIQM, UCIQE |
| Detection | URPC2020 train (5,543) | URPC2020 valid (1,200) | URPC2020 test (800) | P, R, mAP@0.5, mAP@0.5:0.95, per-class AP |

Scripts (run from `ml/`): `scripts.train_funie`, `scripts.eval_enhancement`, `scripts.train_yolo`,
`scripts.eval_detection` (YOLO alone vs FUnIE-GAN → YOLO cascade). Metrics live in `hydrolens_ml/metrics.py`.

## Docker (the whole system, with the trained model)

Step-by-step guide for a new machine or a server: [docs/deployment_guide.md](docs/deployment_guide.md).

```powershell
# needs backend/models/unimamba_best.pt (the trained model, not in git) and backend/.env
docker compose -f docker/docker-compose.yml --env-file backend/.env up -d --build
# website https://localhost:3443 (http://localhost:3000 redirects; self-signed certificate), API docs http://localhost:8000/docs
```
