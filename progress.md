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
| Phase 1: baselines | 🟡 FUnIE-GAN trained and scored ✅; **YOLOv8 training running on Colab** (step 3) |
| Results tables (Phase 1) | Enhancement ✅ filled in below; detection ⏳ after step 4 |
| Web app | **M1 (sign-in) done** ✅; runs in Docker with a placeholder model (`stub-grayworld-0.1`) |

**Next action (user):** let YOLOv8 finish (step 3), run step 4, send screenshots of the step 4 table
and the YOLO training curves. Try the new sign-in screen at http://localhost:3000.
**Next action (Claude):** M3 (upload + validation) and the UniMamba design; record YOLO results when they arrive.

---

## Roadmap (mapped to the SRS: `FYP FINAL DOCXS/HydroLens_SRS_Chapter1-2 1.docx`)

| Phase | Goal | SRS items | Status |
|---|---|---|---|
| 0 | Foundation: backend, database, frontend shell, Docker, datasets, Colab GPU | SI-1–SI-4, POR-1 | ✅ |
| 1 | Two-stage baseline: FUnIE-GAN + YOLOv8, fixed evaluation protocol | FE-3b.5, BO-9 | 🟡 |
| 2 | UniMamba model: shared VMamba-style backbone (2D selective scan) + enhancement decoder + FPN detection head, partial-supervision multi-task training | Module 3/3a/3b, BO-1–BO-4 | ⏳ |
| 3 | Evaluation: UniMamba vs baseline (accuracy, params, FPS), ablations, failure cases | Module 8, BO-7, BO-9–BO-11 | ⏳ |
| 4 | Web platform: auth + roles (M1), upload (M3), dashboard (M2), batch queue (M4), comparison viewer (M5), history (M6), export (M7) | Modules 1, 2, 4–7, FR1–FR7 | 🟡 M1 done |
| 5 | Non-functional checks (REL, USE, PER, SEC, POR), deployment guide, report, viva | Ch. 2.3 | ⏳ |

Phase 1b (serving FUnIE-GAN + YOLOv8 in the web app) was **dropped**: SRS SI-5 says Ultralytics YOLO is
used only for evaluation, not at runtime. The web app keeps the stub model until UniMamba is ready.

### SRS targets vs. where we are
| Target | SRS | Current best | Gap |
|---|---|---|---|
| Enhancement PSNR / SSIM, UIEB test | ≥ 26 dB / ≥ 0.85 (BO-2, PER-1) | 18.21 dB / 0.775 (FUnIE-GAN) | large: see risks |
| Detection mAP@0.5, URPC2020 test | ≥ 78% (BO-3, PER-2) | ⏳ YOLOv8s training | – |
| Parameters / speed | < 12M params, > 65 FPS on T4 (BO-4, PER-3) | baseline = 7.02M + ~11.1M ≈ 18.2M | speed not measured yet |
| Beat the two-stage baseline on all of the above | PER-4, BO-7 | – | Phase 3 |

### Risks to raise with the supervisor early
1. **26 dB PSNR is very ambitious.** The SRS compares with DGNet (25.62 dB) and MuLA-GAN (25.59 dB), which are
   enhancement-only models. UniMamba shares its backbone with detection, and the SRS itself (1.3) says the two
   tasks can conflict. A realistic plan: aim high, but report honestly against the baseline (PER-4), which is
   the comparison the project actually depends on.
2. **65 FPS with Mamba on a T4.** Our pure-PyTorch scan is slower than the official CUDA kernels. UniMamba must
   use Mamba only at low resolutions (short sequences) and measure FPS early, not at the end.
3. **Data mix.** EUVP is 94% of the current enhancement training data, but the test set is UIEB. UniMamba (and a
   fairer FUnIE-GAN rerun) should oversample or fine-tune on UIEB-train.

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

#### FUnIE-GAN training (Colab T4, finished by 2026-12-01)
- 40 epochs × ~3.7 min ≈ **2.5 hours**; 759 iterations per epoch (12,155 pairs, batch 16).
- Best val PSNR **18.57 dB** (UIEB val); this checkpoint is `best.pt`.
- Val PSNR jumps by ±0.7 dB between epochs (16.0–17.8 over epochs 30–39), typical GAN instability, which
  is why the best epoch is picked on val, never on test.
- Losses at epoch 39: G 2.108 (adv 0.415, L1 0.147, VGG 0.221), D 0.215: stable, no collapse.

**Enhancement: UIEB test (90 images, 256×256)** ✅ (2026-12-01)

| Method | PSNR (dB) | SSIM | UIQM | UCIQE |
|---|---|---|---|---|
| raw_input (no enhancement) | 16.94 | 0.7614 | 2.699 | 0.3452 |
| grayworld (classical, no learning) | **18.63** | **0.8066** | 2.611 | **0.3990** |
| funie_gan | 18.21 | 0.7750 | **3.252** | 0.3964 |

**What this shows (for the report):**
- FUnIE-GAN improves on the raw image in every metric (+1.27 dB PSNR, +0.55 UIQM).
- FUnIE-GAN has by far the best **UIQM** (3.25): its images are the most colourful and contrasty.
- But a simple gray-world colour fix scores **higher PSNR and SSIM** than FUnIE-GAN. Likely reasons:
  (a) 94% of FUnIE's training pairs are EUVP, whose targets look different from UIEB's references;
  (b) visible **checkerboard / grid artefacts** in some outputs (transposed convolutions + GAN loss),
  which SSIM penalises. Both are known FUnIE-GAN weaknesses and motivate UniMamba's design
  (UIEB-focused training, upsample+conv decoder, SSIM in the loss as FE-3a.3 requires).
- A useful honest point: the two-stage baseline's enhancement stage is *weak on fidelity*, so the
  comparison UniMamba must win (PER-4) is realistic, while the absolute 26 dB target is not guaranteed.

**Detection: URPC2020 test (800 images, 640 px)** ⏳ (YOLOv8s training)

| Method | P | R | mAP@0.5 | mAP@0.5:0.95 | holothurian | echinus | scallop | starfish |
|---|---|---|---|---|---|---|---|---|
| yolo_raw | | | | | | | | |
| funie_then_yolo | | | | | | | | |

### Next steps
1. (User) Finish steps 3–4 on Colab; send the step 4 table and YOLO training curves.
2. (Claude) Record detection results; answer "does enhancement help detection?".
3. (Claude) Add a speed/size benchmark of the baseline (params + FPS on T4), needed for FE-8.1 / PER-3/4.
4. (Claude) Phase 2: design UniMamba against the SRS (VMamba-style 2D scan, residual enhancement decoder with
   skip connections, FPN detection head, CIoU + focal loss, L1 + SSIM + perceptual loss, partial supervision).
5. (Claude, in parallel) Phase 4 web modules, starting with M1 (registration, login, JWT, Guest role).

### Note for the report
The SRS says EUVP has "more than 20,000 images". That counts all EUVP images; the **paired** subsets
we train on have 11,435 pairs. Use the paired number when describing training data.

---

## Phase 4: Web platform 🟡 (started 2026-12-01)

### M1: User Session Management ✅ (2026-12-01): Module 1, FR1.1–FR1.6
**Backend** (`backend/app/`)
| File | What it does |
|---|---|
| `security.py` | bcrypt password hashing (cost 12); signed JWTs: access 15 min, refresh 7 days, guest 24 h |
| `deps.py` | `get_principal` (who is calling: Researcher or Guest), `require_researcher` (403 for Guests) |
| `schemas/auth.py` | Input rules: valid email; username 3–30 letters/numbers/underscore; password ≥ 8 with a letter and a number |
| `routers/auth.py` | `POST /auth/register`, `/login`, `/guest`, `/refresh`, `/logout`, `GET /auth/me` |
| `main.py` | Validation errors returned as one readable sentence (USE-2) |

| Requirement | How it is met |
|---|---|
| FR1.1 register | Unique email (case-insensitive) and username (case-insensitive); signs the user in straight away |
| FR1.2 login | Email **or** username; 15-min access + 7-day refresh token; one generic error message |
| FR1.3 guest | Guest token with a random guest id, no account, no refresh token |
| FR1.4 logout | Refresh token revoked in the `refresh_tokens` table; client tokens cleared |
| FR1.5 roles | `require_researcher` dependency; History locked for Guests in the UI |
| FR1.6 renewal | `/auth/refresh`; the frontend renews silently when the access token expires |
| SEC-2 | Only bcrypt hashes stored (checked in the test and in PostgreSQL) |
| SEC-4 | Expired, tampered, wrong-type and logged-out tokens all rejected (tests) |

**Extra security (standard practice, no SRS change):**
- **Refresh-token rotation:** every refresh token works once; using it issues a new one.
- **Reuse detection:** if an already-used refresh token appears again (a sign of theft), all of that user's sessions are ended.
- **No account enumeration:** wrong password and unknown user give the same message and take the same time
  (bcrypt always runs).

**Frontend** (`frontend/src/`)
| File | What it does |
|---|---|
| `api.js` | REST client + session store (localStorage); attaches the token, renews once on 401 |
| `session.js` | `useSession()` React hook |
| `pages/AuthPage.jsx` | Mockup M1: Create Account card, Sign In card, Continue as Guest; same validation as server for instant feedback |
| `components/Layout.jsx` | Sidebar from UI-2: Dashboard, Upload, Batch Processing, History (🔒 for Guests), Support, user card + Logout |
| `App.jsx` | Routes; signed-out users are sent to `/login` and returned to the page they wanted afterwards |

**Tests:** `backend/tests/test_auth.py`, 19 tests (21 in total with Phase 0), all passing. Also tested end to end
through Docker (nginx → FastAPI → PostgreSQL): register, me, weak password, bad login, refresh, logout,
refresh-after-logout (401), guest.

**Design note for M3 (SEC-5):** a Guest can get a new guest id by clicking "Continue as Guest" again, so the
10-uploads-per-hour limit must also be counted **per IP address** on the server, not only per guest id.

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
