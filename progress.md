# HydroLens: Progress Log

Running record of what has been built, how, why, and what comes next. Updated after every work
session (newest entries at the bottom of each phase; the **Current status** box is always up to date).

> **Project:** HydroLens, unified underwater image enhancement + marine species detection
> (UniMamba model + web platform). FYP, BS Data Science, COMSATS University Islamabad.
> **Repo branch:** `dev` (work) → `main` (releases).

---

## Current status (updated 2026-12-01)

| Item | State |
|---|---|
| Phase 0: foundation | ✅ Done |
| Phase 1: baselines | 🟡 Code done and tested; **training running on Colab** (user reports step 3, YOLOv8, in progress) |
| Results tables (Phase 1) | ⏳ Waiting for Colab runs to finish |
| Web app | Runs in Docker with a placeholder model (`stub-grayworld-0.1`) |

**Next action (user):** finish `01_baselines.ipynb` steps 3–4 on Colab, then send screenshots of the
Step 2 and Step 4 results tables.
**Next action (Claude):** record results here, then connect the baseline models to the backend.

---

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0 | Foundation: backend, database, frontend shell, Docker, datasets, Colab GPU setup | ✅ |
| 1 | Baselines: FUnIE-GAN (enhancement) + YOLOv8 (detection), fixed evaluation protocol, results tables | 🟡 |
| 1b | Serve baselines in the web app (`BaselinePredictor`), so uploads show real output | ⏳ next |
| 2 | UniMamba: one Mamba-based network doing enhancement + detection together | ⏳ |
| 3 | Experiments: UniMamba vs baselines, ablations, speed | ⏳ |
| 4 | Full web platform: auth, uploads, history, results pages, export | ⏳ |
| 5 | Report, deployment, viva preparation | ⏳ |

Phases 2–5 are a working plan. They will be checked against the SRS document and adjusted.

---

## Phase 0: Foundation ✅ (2026-07-20 → 2026-11-29)

### What was built
| Part | Details |
|---|---|
| Backend | FastAPI app (`backend/app/`), settings in one place (`config.py`: upload limits, token lifetimes, guest quota), `/api/v1/health` endpoint |
| Database | PostgreSQL 16; Alembic migration creates `users`, `batches`, `refresh_tokens`, `images`, `results` |
| Model interface | `Predictor` class in `backend/app/inference/`. Phase 0 uses `StubPredictor` (classical gray-world colour fix, no detections) so the web app can be built before any model is trained |
| API contract | `docs/api_contract.md`: the fixed JSON shape every model must return, so the frontend never changes when the model is swapped |
| Frontend | React 18 + Vite shell showing system status and the species colour legend |
| Docker | `docker/docker-compose.yml`: db + backend + frontend (nginx proxies `/api/` to the backend) |
| ML data | `ml/hydrolens_ml/data/`: paired enhancement dataset (UIEB, EUVP) and URPC2020 detection dataset; `scripts/prepare_data.py` builds fixed splits |
| Colab | `ml/notebooks/00_colab_setup.ipynb`: mounts Drive, clones repo, unpacks data, checks the GPU |

### Datasets (verified on Colab, 2026-11-28)
| Dataset | Use | Size |
|---|---|---|
| UIEB | enhancement (paired, real underwater) | 890 pairs → 720 train / 80 val / 90 test (seed 42) |
| EUVP | enhancement (paired) | 11,435 pairs (dark 5,550 + imagenet 3,700 + scenes 2,185) |
| URPC2020 | detection, 4 classes | 5,543 train / 1,200 valid / 800 test; boxes: holothurian 6,371, echinus 28,624, scallop 13,153, starfish 9,264 |

Note: echinus has ~4× more boxes than the other classes (class imbalance), so per-class AP must be reported, not only mAP.

### Problems met and how they were solved
| Problem | Fix |
|---|---|
| Laptop has no NVIDIA GPU (Intel Iris Xe) | All training on Google Colab T4; laptop used for code, tests, and CPU inference |
| Docker Desktop needed WSL2 + a reboot | Installed via winget, rebooted, verified all 3 containers run (2026-11-29) |
| Docker status commands failed with `JWT_SECRET is missing` | Every compose command needs `--env-file backend/.env` |
| `mamba-ssm` failed to build on Colab (Python 3.13, PyTorch 2.14, CUDA 13: no prebuilt wheel) | Wrote our own Mamba layer in pure PyTorch (below) |

### Pure-PyTorch Mamba layer (2026-11-29, commit `b08ce0d`)
- **File:** `ml/hydrolens_ml/models/backbone/mamba.py`
- **What:** a Mamba-1 block (selective state-space model). The core step h(t) = A·h(t−1) + B·x(t) is
  computed with a parallel scan (log-depth doubling) inside chunks, carrying the state between chunks.
- **Why:** the official package only works with one exact Python/PyTorch/CUDA combination and cannot
  run on CPU. Ours runs on Colab's GPU for training and on a normal CPU server for the website.
- **Checks:** matches a step-by-step reference to ~1e-6; gradients flow; passed the T4 smoke test
  (`Mamba OK: (2, 1024, 64) Tesla T4 pure PyTorch`).
- **Compatibility:** parameter names match `mamba_ssm.Mamba`, so weights load in either. `make_mamba()`
  uses the official CUDA kernels automatically if they are ever installed.
- **Honest limits (for the report):** this approach is known (e.g. open-source "mamba.py",
  "mamba-minimal"); cite it, do not claim it as new. It is slower than the official CUDA kernels;
  real speed is measured during UniMamba training.

---

## Phase 1: Baselines 🟡 (started 2026-11-29)

### Why baselines
The report must show that UniMamba beats established methods. The usual approach is **two separate
models in a row**: an enhancement network, then a detector. Phase 1 builds exactly that, so UniMamba
(one unified model) has a fair, measured target.

### Evaluation protocol (fixed for every model in the project)
| Task | Train | Pick best epoch on | Report on (never seen in training) | Metrics |
|---|---|---|---|---|
| Enhancement | EUVP + UIEB train | UIEB val (80) | UIEB test (90) | PSNR, SSIM, UIQM, UCIQE |
| Detection | URPC2020 train | URPC2020 valid (1,200) | URPC2020 test (800) | Precision, Recall, mAP@0.5, mAP@0.5:0.95, per-class AP@0.5 |

### What was built (commit `f68496a`)
| File | Purpose |
|---|---|
| `ml/hydrolens_ml/models/enhancement/funie_gan.py` | FUnIE-GAN (Islam et al., IEEE RA-L 2020). U-Net generator (7.02M params, matches paper) + PatchGAN discriminator; loss = LSGAN + 7·L1 + 3·VGG19 content |
| `ml/hydrolens_ml/metrics.py` | PSNR, SSIM (full-reference); UIQM (Panetta 2016), UCIQE (Yang & Sowmya 2015) (no-reference, standard for underwater) |
| `ml/scripts/train_funie.py` | Training: Adam 3e-4 (β 0.5, 0.99), batch 16, 256×256, 40 epochs, mixed precision on GPU; keeps best epoch by val PSNR |
| `ml/scripts/train_yolo.py` | YOLOv8s from COCO weights, 640 px, 80 epochs, cosine LR, early stop after 25 epochs without improvement, seed 0 |
| `ml/scripts/eval_enhancement.py` | UIEB test table: raw input vs gray-world vs FUnIE-GAN, plus `comparison.png` |
| `ml/scripts/eval_detection.py` | URPC test table: **YOLO alone** vs **FUnIE-GAN → YOLO** (cascade), per-class AP |
| `ml/notebooks/01_baselines.ipynb` | Colab notebook for all 4 steps; outputs to `MyDrive/hydrolens/runs/` |

### How it works on Colab
- Every training script saves after **every epoch** and **resumes automatically** after a disconnect
  (re-run setup, then the same step).
- Checkpoints are saved atomically (write temp file, then rename), so a disconnect mid-save cannot corrupt them.
- The FUnIE → YOLO step caches the enhanced test images and rebuilds them only when the FUnIE checkpoint changes.

### Testing done before Colab (laptop CPU, tiny settings)
- FUnIE-GAN: shapes correct at 256×256 and 384×640; 2-epoch train + resume works; eval table + image grid produced.
- YOLOv8: 1-epoch train on 0.5% of data works; detection eval on all 800 test images works, including the cascade.
- Bugs found and fixed: table header showed a fixed image size; stale enhanced-image cache was reused after retraining.

### Problems met on Colab
| Problem | Fix |
|---|---|
| `No module named 'scripts'` and `name 'RUNS' is not defined` (2026-11-29) | Setup cell had not run in that session. Every step cell now checks this and gives a clear message (commit `2b7399f`) |

### Results
⏳ Pending. Fill in from the Colab output.

**Enhancement: UIEB test (90 images, 256×256)**

| Method | PSNR (dB) | SSIM | UIQM | UCIQE |
|---|---|---|---|---|
| raw_input | | | | |
| grayworld | | | | |
| funie_gan | | | | |

**Detection: URPC2020 test (800 images, 640 px)**

| Method | P | R | mAP@0.5 | mAP@0.5:0.95 | holothurian | echinus | scallop | starfish |
|---|---|---|---|---|---|---|---|---|
| yolo_raw | | | | | | | | |
| funie_then_yolo | | | | | | | | |

### Next steps
1. (User) Finish steps 3–4 on Colab; send results tables (Step 2 and Step 4) and the training curves.
2. (Claude) Record results above and write a short analysis: does enhancement help detection?
3. (Claude) Phase 1b: `BaselinePredictor` in the backend (FUnIE-GAN + YOLOv8 on CPU), so the web app shows real results.
4. (Claude) Phase 2: design and build UniMamba on top of `mamba.py`.

---

## How to run things (quick reference)

```powershell
# Web app (Docker), from the repo root
docker compose -f docker/docker-compose.yml --env-file backend/.env up --build -d
# open http://localhost:3000   (API health: http://localhost:3000/api/v1/health)

# ML checks on the laptop, from ml/
.\venv\Scripts\activate
python -m scripts.check_env
```

Colab: open `ml/notebooks/01_baselines.ipynb` from GitHub (branch `dev`), set runtime to **T4 GPU**,
run **cell 1 (setup) first in every session**.
