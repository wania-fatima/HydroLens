# HydroLens: Progress Log

Running record of what has been built, how, why, and what comes next. Updated after every work
session (newest entries at the bottom of each phase; the **Current status** box is always up to date).

> **Project:** HydroLens, unified underwater image enhancement + marine species detection
> (UniMamba model + web platform). FYP, BS Data Science, COMSATS University Islamabad.
> **Repo branch:** `dev` (work) → `main` (releases).

---

## Current status (updated 2026-12-26)

| Item | State |
|---|---|
| Phase 0: foundation | ✅ Done |
| Phase 1: baselines | ✅ FUnIE-GAN, YOLOv8s (80 epochs), detection scores and T4 benchmark all done (2026-12-03) |
| Phase 2: UniMamba model | ✅ run 7 trained (120 epochs, best epoch 81): test 22.31 dB / 0.899, mAP@0.5 0.567, 7.07 M, 85.4 FPS compiled + NMS; detection fine-tune (step 3b) running on Kaggle (2026-12-26) |
| Phase 3: evaluation | 🟡 test scores done (above); fine-tune result, ablations, failure cases pending |
| Results tables (Phase 1) | Enhancement ✅, detection ✅ and speed/size ✅ filled in below — **Phase 1 results complete** |
| Web app | **All 7 modules ✅** (M6 History + retention rules done 2026-12-03); Guest vs Researcher features (batch Researcher-only, keep guest results, species CSV reports) ✅ 2026-12-11, mockup theme ✅; **serves the trained UniMamba** (`unimamba-epoch81`, CPU, ~0.6-0.8 s per image) since 2026-12-26 |
| Tests / CI | 69 backend + 41 frontend + 45 ML tests; **GitHub Actions CI passing** ✅ |
| Speed/size benchmark | `scripts/benchmark.py` ✅ (branch `ml/benchmark-script`); CPU run + **T4 run done (2026-12-03)**: pure-PyTorch Mamba scan far too slow, see below |
| Committee question (history retention) | Answered in `docs/data_retention.md` ✅; Guest 24-hour deletion implemented ✅ |

**Next action (user):** set up Kaggle (steps at the top of `ml/notebooks/02_kaggle_baselines.ipynb`), Save & Run All,
send the results cell. Click through
Upload → Result (try Before / After) → Compare → Export, and Batch Processing, at http://localhost:3000.
**Next action (user):** run notebook 03 step 3 (UniMamba training) on Kaggle and send the results cell.
**Next action (user):** rerun notebook 03 step 3 from scratch (run 5 froze at epoch 7; fixed 2026-12-13: 1.5 h check run first, then resume); take `docs/supervisor_brief.md` to the supervisor.
**Next action (Claude):** Phase 3 evaluation once UniMamba is trained; plug the trained model into the web app; slides for the 30% evaluation.

---

## Roadmap (mapped to the SRS: `FYP FINAL DOCXS/HydroLens_SRS_Chapter1-2 1.docx`)

| Phase | Goal | SRS items | Status |
|---|---|---|---|
| 0 | Foundation: backend, database, frontend shell, Docker, datasets, Colab GPU | SI-1–SI-4, POR-1 | ✅ |
| 1 | Two-stage baseline: FUnIE-GAN + YOLOv8, fixed evaluation protocol | FE-3b.5, BO-9 | ✅ |
| 2 | UniMamba model: shared VMamba-style backbone (2D selective scan) + enhancement decoder + FPN detection head, partial-supervision multi-task training | Module 3/3a/3b, BO-1–BO-4 | 🟡 built, speed target met; training ⏳ |
| 3 | Evaluation: UniMamba vs baseline (accuracy, params, FPS), ablations, failure cases | Module 8, BO-7, BO-9–BO-11 | ⏳ |
| 4 | Web platform: auth + roles (M1), upload (M3), dashboard (M2), batch queue (M4), comparison viewer (M5), history (M6), export (M7) | Modules 1, 2, 4–7, FR1–FR7 | ✅ all modules (real model plugs in after Phase 2) |
| 5 | Non-functional checks (REL, USE, PER, SEC, POR), deployment guide, report, viva | Ch. 2.3 | ⏳ |

Phase 1b (serving FUnIE-GAN + YOLOv8 in the web app) was **dropped**: SRS SI-5 says Ultralytics YOLO is
used only for evaluation, not at runtime. The web app keeps the stub model until UniMamba is ready.

### SRS targets vs. where we are
| Target | SRS | Current best | Gap |
|---|---|---|---|
| Enhancement PSNR / SSIM, UIEB test | ≥ 26 dB / ≥ 0.85 (BO-2, PER-1) | 18.21 dB / 0.775 (FUnIE-GAN) | large: see risks |
| Detection mAP@0.5, URPC2020 test | ≥ 78% (BO-3, PER-2) | **78.7%** (YOLOv8s alone); 42.7% FUnIE-GAN → YOLOv8s | baseline already meets it: see detection notes |
| Parameters / speed | < 12M params, > 65 FPS on T4 (BO-4, PER-3) | two-stage baseline 18.15M, **84.7 FPS** (11.8 ms incl. NMS) on T4 | baseline already meets the FPS target; UniMamba must win on size. Planned Mamba blocks alone: 370 ms (2.7 FPS) → **must change the scan** |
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

## Phase 1: Baselines ✅ (2026-11-29 → 2026-12-03)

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
| YOLOv8 step 3 ran ~3 h on **CPU** (`torch-2.14.1+cpu CPU (Intel Xeon)`) although the runtime setting said T4 (2026-12-01) | Colab had connected a CPU-only machine. Stopped the cell, checked with `!nvidia-smi` + `torch.cuda.is_available()`, reconnected: T4 found, restarted step 3, now `CUDA:0 (Tesla T4)`. No checkpoint had been saved, so training restarted from COCO weights. **Always check the first Ultralytics line says `CUDA:0`** |
| "Cannot connect to GPU backend ... usage limits in Colab" during YOLOv8 step 3 (2026-12-02) | Free-tier GPU quota used up (the ~3 h lost on CPU plus the GPU run). Closed the dialog (did **not** pick "Connect without GPU"). `last.pt` is saved to Drive after every epoch, so wait for the quota to come back (usually 12–24 h), then run setup + step 3 and it resumes. Other options: Kaggle (free ~30 GPU h/week) or the teammate's Colab account with the Drive folder shared |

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

**Detection: URPC2020 test (800 images, 640 px)** ✅ (2026-12-03, Kaggle T4, YOLOv8s 80 epochs, 11.13M params)

| Method | P | R | mAP@0.5 | mAP@0.5:0.95 | holothurian | echinus | scallop | starfish |
|---|---|---|---|---|---|---|---|---|
| yolo_raw | 0.814 | 0.706 | **0.787** | 0.451 | 0.761 | 0.890 | 0.677 | 0.819 |
| funie_then_yolo | 0.672 | 0.389 | 0.427 | 0.227 | 0.429 | 0.671 | 0.201 | 0.408 |

YOLO speed in the val log: 7.2 ms inference + 1.1 ms NMS per image (batched val, not the step 5 batch-1 benchmark).

What this shows:
- **Plain YOLOv8s already reaches the SRS detection target** (78.7% ≥ 78%). The target no longer separates UniMamba from the
  baseline: raise it with the supervisor (e.g. ≥ 80%, or "≥ YOLOv8s at under 12M params and > 65 FPS with enhancement included").
- **Putting FUnIE-GAN in front of YOLO almost halves mAP** (78.7% → 42.7%; recall 0.706 → 0.389; scallop 0.677 → 0.201).
  Main cause: domain shift. YOLO was trained on raw images and tested on GAN-enhanced ones (colour and texture changes,
  GAN artefacts on small objects). This is the cascade problem UniMamba's joint training is meant to fix, and a strong
  motivation point for the report. For a fairer cascade baseline, YOLO could be fine-tuned on FUnIE-enhanced train images (optional ablation).

### Next steps
1. ✅ Steps 3–4 done (YOLO finished on Colab, step 4 run on Kaggle 2026-12-03).
2. ✅ Detection results recorded: enhancement-first *hurts* detection (78.7% → 42.7%). Raise the 78% target with the supervisor.
3. ✅ Speed/size benchmark written and run on the Kaggle T4 (2026-12-03). Next: make the Mamba scan fast (see benchmark finding).
4. 🟡 (Claude) Phase 2: UniMamba built on branch `ml/unimamba` (2026-12-03, see "UniMamba v1" below); (User) push the branch, run `03_kaggle_unimamba.ipynb`. Original plan: design UniMamba against the SRS (VMamba-style 2D scan, residual enhancement decoder with
   skip connections, FPN detection head, CIoU + focal loss, L1 + SSIM + perceptual loss, partial supervision).
5. (Claude, in parallel) Phase 4 web modules, starting with M1 (registration, login, JWT, Guest role).

### Speed and size benchmark (2026-12-01, branch `ml/benchmark-script`)
`ml/scripts/benchmark.py` times every model the same way (batch 1, 640 × 640, FP16 on GPU, 50 warm-up +
500 timed runs) and counts parameters; notebook **step 5** runs it on the T4. Rows: FUnIE-GAN, YOLOv8s
(fused, no NMS), the two-stage baseline, + NMS rows when trained YOLO weights exist, and two **Mamba cost
probes**: only the SS2D blocks UniMamba plans at 1/16 (192 ch × 4) and 1/32 (384 ch × 2), and the same plus
Mamba at 1/8. The probes are not UniMamba; they time the one part whose speed is unknown, before the model
is built. Speed does not depend on training, so untrained weights give the real numbers.
Tests: `ml/tests/test_benchmark.py` (5 tests; runs in CI without ultralytics, YOLO rows are then skipped).

**First run: laptop CPU, FP32, 640 px, 3 + 10 runs** (checks the script; PER-3 is measured on the T4):

| Model | Params (M) | ms / image | FPS |
|---|---|---|---|
| funie_gan | 7.02 | 396 | 2.5 |
| yolov8s | 11.13 | 173 | 5.8 |
| two_stage | 18.15 | 620 | 1.6 |
| mamba_planned | 6.49 | 7,202 | 0.1 |
| mamba_if_at_1/8 | 6.77 | 16,248 | 0.1 |

**Finding (raise early):** with the pure-PyTorch scan, the planned Mamba blocks alone are ~40× slower than
all of YOLOv8s on CPU. The scan builds (B, L, d_inner, d_state) tensors and copies them in each of its log
steps, so it is memory-bound. If the T4 run shows the same picture, options in order: (1) use the official
`mamba_ssm` CUDA kernels on the GPU (already wired in `make_mamba`), (2) a chunked matrix-multiply scan
(Mamba-2 "SSD" form), which is fast in plain PyTorch on CPU and GPU, (3) fewer blocks / smaller d_state.
Also: the planned Mamba blocks are already 6.5M parameters of the 12M budget (expand = 2 at 384 channels).

**T4 run (Kaggle, 2026-12-03): Tesla T4, FP16, batch 1, 640 × 640, 50 warm-up + 500 timed runs, trained YOLO weights, Mamba: pure PyTorch**

| Model | Params (M) | ms / image | FPS | Share of 65 FPS budget | GPU memory (MB) | Note |
|---|---|---|---|---|---|---|
| funie_gan | 7.02 | 7.13 | 140.2 | 46% | 159 | |
| yolov8s | 11.13 | 6.54 | 152.8 | 43% | 62 | no NMS |
| two_stage | 18.15 | 11.61 | 86.1 | 75% | 174 | FUnIE-GAN -> YOLOv8s, no NMS |
| yolov8s + NMS | 11.13 | 6.66 | 150.2 | 43% | 56 | trained weights |
| two_stage + NMS | 18.15 | 11.80 | 84.7 | 77% | 174 | trained weights |
| mamba_planned | 6.49 | 370.02 | 2.7 | 2405% | 734 | SS2D blocks only (1/16: 192ch x4, 1/32: 384ch x2) |
| mamba_if_at_1/8 | 6.77 | 673.32 | 1.5 | 4377% | 1390 | SS2D blocks only (1/8 + 1/16 + 1/32) |

What this shows:
- **The two-stage baseline already runs at 84.7 FPS** (> 65 FPS target) on the T4. Like detection, the speed target alone
  does not separate UniMamba from the baseline; the clear win left is **size** (18.15M vs < 12M, one model instead of two)
  plus detection that does not collapse when enhancement is added (42.7% for the cascade). Bring this to the supervisor with the 78% point.
- **The pure-PyTorch Mamba scan is unusable for PER-3**: the planned SS2D blocks alone take 370 ms, 24× the whole 15.4 ms
  budget (~57× slower than YOLOv8s). The scan must change before UniMamba is built. Next: add a chunked (Mamba-2 SSD style)
  scan and try the `mamba_ssm` CUDA kernels on Kaggle, add both as benchmark rows, and pick the design from those numbers.

### UniMamba v1 + fast Mamba (2026-12-03, branch `ml/unimamba`, commits `f45e5d6`, `01c7f7c`)
Chosen from the "stand out" list: **A2** (a fast Mamba in plain PyTorch) and **A1** (enhancement that does not hurt detection).

**A2: Mamba-2 / SSD scan** (`hydrolens_ml/models/backbone/mamba2.py`). Mamba-2 has one scalar decay per head, so the
scan inside a 64-step chunk is a masked matrix product and only one small state per chunk is carried on: all matmuls,
no (L, d_inner, d_state) tensor. Same parameter names as `mamba_ssm.Mamba2`. In SS2D (`backbone/ss2d.py`) the per-token
projections now run once per map, only the scan sees the four orders (`Mamba2.forward_cross`, equal to four separate
scans, tested). CPU, planned SS2D blocks at 640 px: **5,210 ms → 481 ms** (Mamba-1 → Mamba-2), and 6.49M → 4.67M params.
**T4 (Kaggle, 2026-12-03, notebook 03 step 2, FP16, batch 1, 640 px, untrained weights):**

| Model | Params (M) | ms / image | FPS | Share of 65 FPS budget | GPU memory (MB) |
|---|---|---|---|---|---|
| funie_gan | 7.02 | 7.12 | 140.4 | 46% | 159 |
| yolov8s (no NMS) | 11.13 | 6.03 | 165.9 | 39% | 62 |
| two_stage (no NMS) | 18.15 | 11.46 | 87.3 | 74% | 174 |
| mamba2_planned (SS2D blocks only) | 4.67 | **20.49** (Mamba-1: 370.02) | 48.8 | 133% | 170 |
| mamba2_if_at_1/8 | 4.88 | 38.23 | 26.2 | 248% | 298 |
| unimamba | 7.86 | 30.15 | 33.2 | 196% | 256 |
| unimamba + NMS | 7.86 | **31.03** | **32.2** | 202% | 202 |

A2 worked: the Mamba blocks are **18× faster on the T4** (370 → 20.5 ms). But the whole UniMamba runs at 32 FPS, about
**2× too slow** for PER-3 (31 ms vs 15.4 ms); the Mamba blocks are still two thirds of it. Training is on hold until the
model fits the budget.

**Where the time goes (T4, FP16, 640 px, untrained, depth 4 + 2, no NMS):** stem (ResNet) 2.61 ms · stage4 (4 SS2D @1/16)
**15.82 ms** · stage5 (2 SS2D @1/32) 4.52 ms · enhancement decoder 4.19 ms · neck + head 4.12 ms · whole model 28.67 ms.
Fewer blocks: depth 2 + 2 = 20.85 ms (7.06M), 2 + 1 = 18.73 ms (5.53M), 1 + 1 = 14.80 ms (5.13M).
`torch.compile` of the 4 + 2 model: 15.50 ms (max-autotune-no-cudagraphs), **15.39 ms (reduce-overhead)**, about half,
because Mamba-2's many small element-wise ops are fused and replayed as one CUDA graph.

**Decision (2026-12-03): depth 2 + 2 + torch.compile** (`depths=(2, 2)` is now the default, 7.06M params;
`compile_for_inference()` in unimamba.py; benchmark `--compile` adds "(compiled)" rows; notebook 03 uses it). 4 + 2 compiled
sits exactly on the 15.4 ms line with no room for NMS; 2 + 2 keeps both Mamba stages (the contribution) and should land
around 11-12 ms compiled (to be confirmed by notebook 03 step 2). torch.compile is still plain PyTorch (no custom kernels).

**Confirmed on the T4 (notebook 03 step 2, 2026-12-03, depth 2 + 2, untrained weights, FP16, batch 1, 640 px):**

| Model | Params (M) | ms / image | FPS | Share of 65 FPS budget |
|---|---|---|---|---|
| two_stage (FUnIE-GAN -> YOLOv8s, no NMS, not compiled) | 18.15 | 13.44 | 74.4 | 87% |
| unimamba (not compiled) | 7.06 | 23.40 | 42.7 | 152% |
| unimamba + NMS (not compiled) | 7.06 | 23.67 | 42.3 | 154% |
| unimamba (compiled) | 7.06 | 12.58 | 79.5 | 82% |
| **unimamba + NMS (compiled)** | **7.06** | **13.24** | **75.5** | **86%** |

**PER-3 met: 75.5 FPS with NMS (> 65) and 7.06M params (< 12M)**, 2.2 ms under budget. Caveats for the report: the NMS time
is with untrained weights (re-measure in step 6 with best.pt); the baselines were not compiled (a fair "both compiled"
row can be added later); Kaggle T4 timings varied ~10% between sessions (FUnIE 7.1 vs 8.2 ms). Next: train (step 3).

### SRS alignment pass before training (2026-12-04)
Checked the model against the SRS text. Two mismatches and one missing ablation were found and fixed:
- **FE-3b.2 objectness:** the head now has an objectness output next to the box distances (YOLOX-style, from the box
  branch); confidence = sigmoid(class) x sigmoid(objectness).
- **FE-3b.3 CIoU + Focal loss:** species = focal loss (RetinaNet), objectness = quality focal loss (GFL) towards the
  IoU-aware box quality, box = 1 - CIoU; each divided by the number of positives (YOLOX). Gains 5 / 1 / 1.
  Overfitting 2 URPC images: 99.5% mAP@0.5 after 50 steps (the old head needed ~200).
- **BO-10 / FE-8.2 ablations**, all in `train_unimamba.py`: (a) separate backbones `--tasks detect` / `--tasks enhance`
  (same iterations), (b) loss weighting `--w-det/--w-enh` or `--uncertainty`, (c) **`--no-skips`** (new: decoder
  without encoder skips; the residual to the input stays). Single-task models are scored only on their task
  (`eval_unimamba.py --name`). The no-Mamba ablation is not in the SRS: optional, ask the supervisor.
- **Training defaults:** 120 epochs (most of the network starts untrained, unlike COCO-pretrained YOLOv8s);
  `scripts/memcheck_unimamba.py` measures peak GPU memory and time per step for batch 8/12/16/24 to choose the batch.
- **Benchmark `--compile`** now also compiles FUnIE-GAN, YOLOv8s and the two-stage pipeline (fair PER-4 comparison).
- Notebook 03 rebuilt: speed check, memcheck (2b), training with `BATCH`, progress, test scores, trained speed,
  an ablation cell (`ABLATION = 'shared' | 'det_only' | 'enh_only' | 'uncertainty' | 'no_skips'`, 40 epochs each,
  `shared` is the 40-epoch reference), all results. Switches at the top of each cell skip it in a background run.
- Still open from the SRS: BO-11 / FE-8.3 failure-case analysis (after training); the hybrid backbone (ResNet-18 stem
  + VMamba stages) must be described as such in the SDS. Tests: 33 ML tests.

### Scope-evaluation comments + fair baseline (2026-12-11)
The scope evaluation asked: (1) is dynamic weighting (GradNorm) or uncertainty loss used so restoration does not
cannibalise detection features, (2) explicit VRAM strategies (mixed precision, gradient checkpointing), (3) how batching
handles the disjoint datasets (UIEB vs URPC). What was already there: uncertainty weighting (as an ablation flag), AMP,
partial-supervision batching. What was added:

| Change | Where | Why |
|---|---|---|
| **GradNorm** (Chen et al., 2018), now the default `--weighting gradnorm` (also `fixed`, `uncertainty`) | `losses.GradNorm`, `train_unimamba.py` | balances the two tasks' gradient sizes on the last shared layer (stage5's last SS2D block), scaled by how fast each task is learning; weights updated in closed form every `--gradnorm-every 4` steps (no second-order backward) |
| **Gradient-conflict measurement** | `losses.task_grad_stats`, log columns `cos_stem`, `cos_stage4`, `cos_stage5` | cosine between detection and enhancement gradients per shared stage every 200 steps: evidence for or against "cannibalising" |
| **Gradient checkpointing** `--grad-checkpoint` | `MambaStage` / `UniMamba.set_grad_checkpointing` | recomputes only the SS2D blocks (LayerNorm; recomputing BatchNorm would update its running stats twice) |
| **Gradient accumulation** `--accum N` | `train_unimamba.py` | large effective batch on a small GPU |
| **Memory table** | `memcheck_unimamba.py` rows `fp32` / `amp` / `amp+ckpt` | VRAM numbers for the report |
| **UIEB oversampling** `--uieb-repeat 6` (default) | `train_unimamba.py` | EUVP was 94% of the pairs while the test set is UIEB (risk 3); now UIEB is ~27% |
| **Fair two-stage baseline** | `scripts/train_cascade_yolo.py`, `eval_detection --cascade-weights`, notebook 03 step B | the 42.7% cascade used a YOLO trained on raw images (domain shift). YOLOv8s is now also fine-tuned (40 epochs, same recipe, from our best.pt) on FUnIE-enhanced URPC train and scored as `funie_then_yolo_ft`. Enhanced splits cached in `processed/urpc_funie/<split>/` |
| Notebook 03 | step 2b (3 memory modes), step 3 (`MEM_FLAGS`), progress shows `w_*` and `cos_*`, ablations `fixed` / `uncertainty` (`shared` = GradNorm), step B | |
| Supervisor brief | `docs/supervisor_brief.md` | target issues + proposals (committed ≥ 21 dB / ≥ 78.7%, stretch 26 dB / 80%), "why UniMamba", answers to the scope comments, 5 decisions (targets, fair baseline, YOLO teacher for distillation under SI-5, no-Mamba ablation, published comparisons) |

**Checks:** 39 ML tests (new: GradNorm shrinks the task with the larger gradient and favours the slower task, ignores
AMP overflow; gradient stats give cosine ±1 on known cases and leave `.grad` alone; checkpointing gives identical
gradients; enhanced splits + YOLO data file + cache). CPU smoke run of real training with GradNorm + checkpointing +
`--accum 2` + resume: weights moved 1.00 → 0.84 / 1.16 and resumed correctly. **Bug caught by the smoke run:** the loss
used the GradNorm weight buffer, which `update()` then changed in place before the backward pass (autograd version
error); `forward()` now uses a snapshot, with a regression test. Not yet run on the T4 (memcheck modes, GradNorm cost
per step).

**Kaggle run 2026-12-11 (notebook 03, commit `2809084`):**
- Memory check (T4, enhancement batch 8 at 256 px): batch 8: fp32 9.76 GB / amp 5.37 / amp+ckpt 2.36 (0.96 / 0.57 / 0.69 s per step);
  batch 12: fp32 12.78 / **amp 7.15** / amp+ckpt 2.99 GB (1.24 / **0.77** / 0.94 s). AMP saves 44%, AMP + checkpointing 77%, for
  +22% step time. Batch 16 and 24 reported out of memory in every mode, but that is probably a memcheck bug (after the fp32 OOM the
  exception keeps the failed run's tensors alive, so later modes fail too); to fix. **Chosen: batch 12, amp, no checkpointing**
  (11.9 h of steps for 120 epochs + validation, so two sessions).
- Speed check, everything compiled (FP16, batch 1, 640 px): FUnIE-GAN 5.60 ms (178 FPS), YOLOv8s 3.38 ms (296 FPS),
  **two-stage 8.75 ms (114.3 FPS)**, **UniMamba 12.59 ms (79.4 FPS), + NMS 13.24 ms (75.5 FPS)**. PER-3 confirmed, but with fair
  compilation the two-stage pipeline is **~44% faster** than UniMamba (the CNNs gain more from torch.compile / CUDA graphs than the
  Mamba blocks). Speed is no longer a UniMamba win against the baseline (PER-4); the wins are size (7.06M vs 18.15M) and one model.
  Supervisor brief corrected (Issue 4 + decision 5). Idea to test: 2 scan directions per SS2D block instead of 4 (alternating
  rows / columns between blocks) to cut the Mamba cost.

**Faster design candidates (2026-12-11, to pick before training):** `Mamba2.forward_cross(..., orders)` now takes any
subset of the four scan orders; `UniMamba(scan="alt2")` gives each SS2D block 2 orders, alternating rows (forward + reversed)
and columns between blocks. Same parameters, half the scan work; every block still sees the whole map (a row-major sequence
runs through all rows). Also `d_state` (default 64). Train flags `--scan`, `--d-state` (stored in the checkpoint config).
Benchmark `--variants alt2 alt2_ds32 cross4_ds32 alt2_d12` (compiled rows); notebook 03 **step 2c**, and `DESIGN_FLAGS` in
step 3 and the ablation cell. CPU (4 threads, 640 px, uncompiled): Mamba stages 303 ms → **178 ms with alt2** (−41%),
145 ms alt2_ds32, 119 ms alt2_d12; whole model 947 → 789 ms (−17%; on CPU the stem and the full-resolution decoder
dominate). T4 compiled numbers decide. Test: two-order scans equal separate scans, four orders = rows + columns pairs.
**T4 result (Kaggle, 2026-12-11, step 2c, compiled, FP16, batch 1, 640 px, untrained):** unimamba (cross4) 12.21 ms / 81.9 FPS
(+ NMS 12.77 ms / 78.3); **alt2 10.03 ms / 99.7 FPS (+ NMS 10.53 ms / 95.0)**, −18% at the same 7.06M params; alt2_ds32 9.78 ms
(+ NMS 97.2 FPS, only 2.5% more for a smaller state); cross4_ds32 12.19 ms (no gain: the state size is not the bottleneck, the
number of scans is). Uncompiled baselines this session: two-stage 11.58 ms (86.4 FPS); compiled two-stage was 8.75 ms (114 FPS)
in the earlier session. **Decision: `--scan alt2`** (fastest design that keeps every parameter; ~13% behind the compiled
two-stage pipeline, 46% above the 65 FPS target). The step 2c kernel then died while compiling alt2_d12 (probably RAM:
every compiled variant was kept alive); the benchmark now frees each variant (`torch._dynamo.reset()`) before the next.
**Same-day rerun of step 2 (compiled baselines):** FUnIE-GAN 5.11 ms (195.7 FPS), YOLOv8s 3.30 ms (303.3), **two-stage
8.43 ms (118.6 FPS)**, UniMamba cross4 12.20 ms (82.0; matches step 2c's 12.21, so the sessions compare). So alt2 (10.03 ms)
is ~16% below the compiled two-stage pipeline. Memcheck rerun (cross4): batch 12 amp 7.14 GB, 0.86 s/step (13.2 h of
steps for 120 epochs); batch 16/24 again "out of memory" in every mode: fixed in memcheck (the OOM exception's traceback
kept the failed step's tensors alive); memcheck now also takes `--scan` (default alt2). Supervisor brief updated (Issue 4,
table).
**Training started (2026-12-11, Kaggle notebook 03 Version #1, Save & Run All):** `--scan alt2 --batch 12`, GradNorm,
AMP, no checkpointing; log: `params=7.06M weighting=gradnorm det_train=5543 enh_train=15755 (UIEB x6) iters/epoch=461
epochs=0->120`. Stops itself at 10.5 h; resume by adding this version's Output as input (same DESIGN_FLAGS).
**Data-loading bottleneck found and fixed (same day):** the log showed ~2.0-2.6 s per step (100 steps in 205-260 s) while
memcheck measured ~0.8 s of GPU work: 120 epochs would have taken ~32 h, the whole weekly Kaggle quota. Cause: URPC images
are 1920 x 1080 JPEGs and each mosaic sample decodes four at full size before shrinking them to 640 px; with 2 loader
workers the GPU waited for data. Fix: `detection.open_rgb` uses JPEG draft mode (decodes directly at 1/2 scale, 960 x 540;
boxes are normalised, so unaffected), also for validation; `--workers` default now min(4, CPU count). Laptop, one core:
mosaic sample 266 → 136 ms, validation sample 31 ms. The first run was stopped after ~25 min and restarted with the fix.
**Restarted run (commit `4c320a3`): speed fixed** (100 steps in 65-87 s, ~0.7 s per step; epoch incl. validation 6.5 min, so
120 epochs ≈ 13 h, two sessions). **But epoch 0 showed a GradNorm problem:** `w_det 0.34 w_enh 1.66` after one epoch and still
falling; PSNR 13.94 dB (below the 16.9 dB of the raw input); val mAP50 0.131; grad cos stem −0.068, stage4 −0.047, stage5
−0.001 (mild conflict). Cause: GradNorm's "training rate" compares each loss with its value at step 0, but the enhancement
decoder starts as the identity, so its first loss is already low and any early rise looked like "enhancement is lagging":
GradNorm kept moving weight from detection to enhancement, i.e. towards exactly the cannibalisation the evaluators asked
about. **Fix:** weights stay at 1 during the LR warm-up (1,000 steps); L(0) = mean loss at the end of the warm-up; each weight
bounded to 0.5-1.5 (`--gradnorm-min`). Tests: warm-up holds the weights and averages the losses, a lasting imbalance stops at
the bound. Run stopped at epoch 1 and restarted with the fix. (Report: this is a good failure case to describe in the
multi-task section.)
**NaN divergence (Version #2, old code, which had kept running):** at epoch 1, iter ~800-860 every detection loss became
NaN, then from epoch 2 also the enhancement L1 (the weights themselves had blown up); val mAP 0. It happened while the LR
warm-up approached its peak of 1e-3 (step 1,000). AdamW 1e-3 is a large-batch setting (VMamba uses it with batch 1024;
transformer detectors use ~1e-4 at batch 16). **Fixes:** default `--lr 2e-4`; a step whose loss is not finite is skipped
(no backward, counted in the epoch line), training stops after 50 in a row; weights that are not finite at the end of an
epoch are never saved (last.pt stays at the last good epoch); Mamba-2 clamps the step-size input to ±20 before softplus, so
an fp16 overflow in in_proj cannot become −inf − (−inf) = NaN in the scan.
**Version #3 (commit `7ab9069`, all fixes) is training.** Setup took ~15 min on this machine (slow disk: URPC prep 13 min);
~0.8-1.6 s per step. Epoch 0: val mAP50 0.138, mAP50-95 0.066, PSNR 15.21 dB, SSIM 0.730, fitness 0.381, w 1.00 / 1.00
(warm-up), grad cos stem +0.044, stage4 −0.000, stage5 +0.013 (no conflict yet), 11.2 min per epoch, so ~55 epochs in this
session. To watch: PSNR must climb past the raw input's 16.9 dB within the first ~5 epochs.

**Published UIEB models checked (2026-12-11):** DGNet (arXiv 2312.06999): 0.2M / 0.7M params, UIEB-only (T800 / V90),
crops 256 → 400 px, L1 + SSIM + CLAHE pseudo-label loss, AdamW 1e-3 batch 5; 25.623 dB / 0.929 (0.7M); 26.3 FPS at 480p on
an RTX 3090 (small model). MuLA-GAN (arXiv 2312.15633): U-Net GAN + spatial/channel attention, 256 px, 800 random UIEB
pairs for training, the remaining 90 for testing; 25.59 / 0.893; params and FPS not given; its table seems to list FUnIE-GAN
at ~21.0 dB (to verify). Lesson: the gap to 25.6 dB is training distribution + split + single task, not size. To do after the
main run: UIEB-only enhancement fine-tune; FUnIE-GAN retrained the same way for a fair baseline. Brief updated (Issue 3).

**Revised targets (2026-12-11).** The supervisor allows changing the targets (they were set before any training) as long as the
new ones still beat existing solutions. Literature checked and kept in `docs/related_work.md` (UIEB: Shallow-UWnet 17-19 dB,
DualOadamNet 0.31M 23.16 dB, PIC-UIE 9.5K 24.14 dB, Water-Net 24.36, MuLA-GAN 25.59, DGNet 25.62; URPC2020 mAP@0.5:
plain YOLOv8 78.3, EPBC 79.0, YOLOv5s 79.5, joint enhancement learning 79.93, YOLOv8-MU 80.9, ALW-YOLOv8n 82.1, DLFE-YOLO
84.4; joint methods report mAP but not UIEB PSNR). New targets: **BO-2 / PER-1 ≥ 22 dB, ≥ 0.85 SSIM** (stretch 24 dB / 0.90);
**BO-3 / PER-2 ≥ 78.7% mAP@0.5** (= YOLOv8s on our split) and above every two-stage pipeline (stretch 80%); **BO-4 / PER-3
≤ 8M params, ≥ 80 FPS incl. NMS** (80 not 90: 95 FPS was measured untrained, NMS grows with trained weights); **PER-4**:
beat the two-stage baselines (with and without the enhanced-image fine-tune) on params, PSNR/SSIM and mAP, and meet PER-3
(no longer "faster": the compiled two-stage pipeline is). Revised copies written next to the originals (originals untouched):
`FYP FINAL DOCXS/HydroLens_SRS_Chapter1-2 (revised targets).docx` and `HydroLens_SDS_Chapter1-3 (revised targets).docx`
(the 8 target paragraphs; labels keep their bold). Brief: "Revised targets" table. Still to update in the SDS: the
"Measured size and speed" paragraph (75.5 FPS, 4-direction scan) → alt2 design, 95 FPS.

**A1: UniMamba v1** (`hydrolens_ml/models/unimamba.py`, **7.86M params**, ~25 GMAC at 640 px):
- backbone: ResNet-18 stem/layer1/layer2 (ImageNet init) at 1/2, 1/4, 1/8; conv down + 4 SS2D (Mamba-2) at 1/16 (192 ch); conv down + 2 SS2D at 1/32 (384 ch)
- enhancement: U-Net decoder with skips back to full size, predicts a correction added to the input (zero-init, starts as identity)
- detection: FPN + PAN neck (96 ch) and an anchor-free decoupled head at strides 8/16/32 (class logits + ltrb distances)
- **detection reads the raw image's features, never the enhanced image**: the cascade's 78.7% → 42.7% drop cannot happen by design
- losses (`hydrolens_ml/losses.py`): enhancement L1 + 0.5(1 − SSIM) + 0.05 VGG; detection task-aligned assignment (TOOD), (1 − CIoU) box loss and IoU-aware BCE class loss (YOLOv8-style gains 7.5 / 0.5); optional learned uncertainty weighting (`--uncertainty`, ablation)
- training (`scripts/train_unimamba.py`): partial supervision, each step one URPC batch (mosaic + scale/colour jitter, 640 px, detection loss) + one EUVP/UIEB batch (256 px, enhancement loss), one backward; AdamW 1e-3, warm-up + cosine, EMA, AMP, mosaic off for the last 10 epochs, resumable, `--max-hours`. best.pt by fitness = (mAP@0.5 / 0.78 + PSNR / 26) / 2
- evaluation (`hydrolens_ml/det_metrics.py`, `evaluation.py`, `scripts/eval_unimamba.py`): our own mAP code with the Ultralytics protocol (conf 0.001, NMS 0.7, 101-point AP, mean over classes present), so no YOLO code is needed (SI-5); test tables put the baseline rows next to UniMamba
- benchmark: new rows `mamba2_planned`, `mamba2_if_at_1/8`, `unimamba`, `unimamba + NMS` (`--unimamba` for trained weights, `--skip-mamba1`)
- Kaggle: `notebooks/03_kaggle_unimamba.ipynb` (setup → speed check → train 80 epochs, 10.5 h per session, resumes → progress → test scores → trained speed → results)

Checks: 32 ML tests (SSD scan = step-by-step loop, Mamba-2 causal, cross-scan = four scans, TAL assigner, CIoU, SSIM,
mAP on hand-made cases, mosaic boxes stay on their objects, UniMamba shapes/size). Overfitting 2 URPC images for 300 steps
reached ~100% mAP@0.5 with batch statistics (loop, loss and decoding work). Smoke-trained and evaluated end to end on CPU.
Bug found by the mosaic test and fixed: labels of a tile hanging off the mosaic canvas were not clipped.

Risks / open: T4 speed of the full model not measured yet (target 15.4 ms; the ResNet stem at 640 px alone is ~8 GMAC);
detection trains from an ImageNet stem while YOLOv8s started from COCO, so 78% mAP is not certain; the UIEB 26 dB target is
still far (FUnIE 18.2 dB).

### Moving training to Kaggle (2026-12-03)
**Why:** the free Colab GPU quota ran out during YOLOv8 step 3 (see Problems). Kaggle gives ~30 free T4 hours a
week and can run a notebook in the background for up to 12 h ("Save & Run All"), so the tab need not stay open.

**What was built (branch `ml/benchmark-script`):**
| Piece | What it does |
|---|---|
| `ml/notebooks/02_kaggle_baselines.ipynb` | Kaggle twin of the Colab notebook with one-time setup steps at the top: setup → continue YOLOv8 → progress → step 4 (only when training is finished) → step 5 benchmark → all results tables in one cell |
| `ml/scripts/kaggle_setup.py` | Kaggle has no Drive. Finds the datasets under `/kaggle/input` at any depth (unpacked, or `raw.zip` left packed) and links them as `<data>/raw`; copies earlier runs (from the uploaded Drive `runs` folder **or** an earlier notebook version's output) into `/kaggle/working/runs`, always taking the copy with the most epochs and never replacing a run with an older copy |
| `train_yolo.py`: cross-machine resume | `last.pt` stores the dataset file and output folder of the machine that started the run (`/content/...`). On resume the script now passes this machine's `data` and `save_dir`, so a Colab run continues on Kaggle (and back) |
| `train_yolo.py --max-hours` | Stops right after `last.pt` is saved once the limit has passed, so the checkpoint stays resumable (Kaggle kills sessions at 12 h; the notebook uses 10.5 h). It does not interrupt a run that is ending anyway |
| `train_yolo.py`: finished runs | Ultralytics marks a finished run with `epoch = -1` in `last.pt`; the script now says "already finished" instead of crashing on "nothing to resume", so Run All is safe to repeat |

**Tests:** `ml/tests/test_kaggle.py` (5): finding datasets at any depth, unpacked and zipped data, a clear error
when no dataset is attached, picking the furthest run copy and never going backwards, and one **end-to-end
move**: a tiny YOLOv8n run is started under machine-A paths, stopped after epoch 1, copied to machine-B paths
with A deleted, paused by `--max-hours` after epoch 2, then finished; nothing is written back to A,
`results.csv` continues, and a further run reports "already finished". All 15 ML tests pass locally (the
symlink test is skipped on Windows and runs in CI on Linux).

**Note:** if training later goes back to Colab, upload the newer `yolov8s_urpc` folder from the Kaggle output
to Drive first; the resume logic works in both directions.

### Note for the report
The SRS says EUVP has "more than 20,000 images". That counts all EUVP images; the **paired** subsets
we train on have 11,435 pairs. Use the paired number when describing training data.

---

## Phase 4: Web platform ✅ (2026-12-01 → 2026-12-03)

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
(Done in M3, see below.)

### M1 upgrades ("level-ups" approved by the user, 2026-12-01)
| Upgrade | How | Why it matters |
|---|---|---|
| 1. Password-guessing protection | `app/ratelimit.py`: 5 failures per account or 20 per IP within 15 min → locked 5 min, HTTP 429 + `Retry-After` | Stops brute-force attacks; easy to demo |
| 2. Safer token storage | Refresh token in an **httpOnly, SameSite=Strict cookie** limited to `/api/v1/auth`; access token only in memory; page reload silently renews via the cookie; guests keep their token for the tab only | A malicious script (XSS) cannot steal a long-lived token |
| 3. Better sign-in UX | Show/hide password button; live 5-level strength meter (`passwordStrength.js`) | Fewer typos and weak passwords |
| 4. Continuous integration | `.github/workflows/ci.yml` runs backend, frontend and ML tests on every push; CI badge in README | Proof the project works, on every change. **First run passed** (commit `d1c6243`) |

Supporting changes: nginx forwards the real client IP (`X-Forwarded-For`) and uvicorn trusts it
(`--proxy-headers`); the backend port is bound to `127.0.0.1` so nobody can bypass nginx and fake their IP.
Frontend tests: Vitest + React Testing Library (`frontend/src/test/`). ML unit tests: `ml/tests/test_models.py`
(scan matches reference, Mamba is causal, FUnIE-GAN size 7.02M, metrics behave).

### Mockup theme (2026-12-01)
Dark ocean palette (navy `#0a0f1a`, cards `#151c2b`, cyan accent `#22d3ee`), the **droplet logo**
(`components/Logo.jsx`, also the browser-tab icon), lucide line icons in the sidebar, and M1 rebuilt to match
the mockup: "Marine Vision **Redefined.**" hero, Sign In card with Continue as Guest, Create Account card.
The hero picture is an animated SVG drawing (`components/OceanArt.jsx`), so no licensed photo is needed;
animation turns off for users who prefer reduced motion. Verified with a headless-Chrome screenshot.

### M3: Image Upload and Validation ✅ (2026-12-01): Module 2, FR3.1–FR3.12
**Flow:** choose/drop a file → browser checks it → upload with progress bar → "Process Image" →
Queued (with position) → Processing → the result dashboard opens automatically.

**Backend**
| File | What it does |
|---|---|
| `app/imaging.py` | Checks the real file signature (magic bytes), that it matches the declared type, that Pillow can decode it, size ≤ 10 MB, sides ≥ 32 px, ≤ 50 MP (decompression-bomb guard). Preprocess: EXIF rotation, RGB, shrink longest side to 1024 (smaller images untouched, LI-4), 256 px thumbnail |
| `app/storage.py` | All file access in one place (originals, processed, thumbnails, enhanced); refuses paths outside the storage folder. Swappable for S3 later |
| `app/worker.py` | FIFO queue in the database; one background thread, one image at a time (LI-8); a failure marks that image Failed and moves on (REL-2) and is logged with time + image id (REL-4); images interrupted by a restart are re-queued |
| `app/routers/images.py` | `POST /images`, `POST /images/{id}/process`, `GET /images/{id}`, `DELETE /images/{id}`, `GET /images/{id}/{original,enhanced,thumbnail}`, `GET /uploads/quota` |
| Migration `7c1e2a9d4b10` | `images.client_ip` for the per-IP Guest limit |

| Requirement | How it is met |
|---|---|
| FR3.3 browser checks | Type + extension, size, empty file, real dimensions; dismissible error banner naming the file and the reason |
| FR3.4 / SEC-3 server checks | Magic bytes must match the declared MIME type, e.g. a PNG renamed to .jpg is rejected |
| FR3.5 / FR3.6 | 1024 px processed JPEG + 256 px thumbnail |
| FR3.7 progress | XMLHttpRequest upload progress: percent and seconds remaining |
| FR3.8 cancel | Abort during upload, or delete before processing; a cancelled upload frees its Guest slot |
| FR3.9 / SEC-5 guest limit | 10 per hour counted per guest session **and** per IP; notice shows "N of 10 left, resets in M min"; 429 + `Retry-After` |
| FR3.10 / FR3.12 | REST endpoints; model runs once per image; result screen opens when done |
| FR3.11 statuses | Uploading → Ready → Queued (position) → Processing → Completed / Failed (with Retry) |
| SEC-1 privacy | Every image endpoint checks the owner; anyone else gets 404 |

### M2: Processing Result Dashboard (core) ✅ (2026-12-01): FR2.1–FR2.9
`pages/ResultPage.jsx`: summary cards (processing time, detections, average confidence, FR2.6), enhanced
image with colour-coded boxes and "Species NN%" labels drawn as SVG in image pixel space (FR2.4, FR2.5,
UI-4, UI-6), detection list sorted by confidence (FR2.2), "No marine species detected." empty state (FR2.7),
Compare and Export buttons (FR2.8, FR2.9) leading to M5/M7 (next). Images are fetched with the auth
token and shown as blob URLs (an `<img>` tag cannot send the token).

**Tests:** `backend/tests/test_images.py` (18 tests: resizing, thumbnails, 5 kinds of invalid file, FIFO order,
contract-shaped detections, failure isolation, restart recovery, cancel, privacy, guest limit incl. new-session
bypass, researcher unlimited). Frontend: `upload.test.jsx` (file checks, overlay colours and labels).
**End-to-end through Docker:** a real UIEB image (800×450) uploaded as a Guest → queued (position 1) →
processed in 47 ms (stub) → enhanced PNG downloaded; another guest gets 404; quota shows 9 of 10 left.

### Committee question: how long is a Researcher's history kept? (2026-12-01)
Full answer: **`docs/data_retention.md`**. Summary: keep history **5 years by default (configurable)** using
three tiers. (1) Record + thumbnail kept for the whole period (~20 KB per image). (2) The 1024 px input kept
for the whole period (~250 KB), so any result can be rebuilt. (3) Large files kept short-term (enhanced PNG
90 days, original upload 30 days), and old enhanced images are **regenerated on demand** with the recorded
model version. A heavy user (20 images/day for 5 years) needs ~10 GB instead of ~180 GB. Plus: daily clean-up
job, per-user quota with an 80% warning, export/delete by the user, Guest data deleted after 24 h, nightly
backups, and S3 lifecycle tiers for cloud deployment. Proposed SRS additions: FR6.4–FR6.6, REL-5, SEC-7.
To be implemented with M6 (History).

### Result-screen level-ups (approved by the user, 2026-12-01)
| Upgrade | How |
|---|---|
| Before / After slider | `components/BeforeAfter.jsx`: original clipped over the enhanced image; a real range input drives it (mouse, touch, arrow keys); switch "Detections / Before / After" on the result card |
| Highlight a detection | Hover or click a list item or a box: that box gets thicker, others dim; each box has a hover tooltip "Species NN% confidence" (`components/DetectionOverlay.jsx`) |
| Guest data deleted after 24 h (SEC-7) | `worker.cleanup_guest_data()` runs every 10 min in the worker thread: deletes Guest images, results, files and empty batches older than `GUEST_RETENTION_HOURS` (24); Researcher data untouched; queued/processing images wait until done |

### User acceptance check (2026-12-01)
The user tested **Upload, Compare and Download (PNG/JSON)** in the browser: all passed ✅.

### Sign-in hero picture replaced (2026-12-01, user request)
The SVG drawing looked off, so it was replaced with the user's own photo (`Desktop/hero.png`, converted to
`frontend/src/assets/hero.webp`, 183 KB) and animated in pure CSS (`components/HeroScene.jsx`): slow Ken Burns
drift (28 s), shimmering light rays, moving caustic light, 10 rising bubbles and a soft vignette. All motion
stops for users who prefer reduced motion. The old `OceanArt.jsx` was removed. Verified with headless-Chrome
screenshots taken 9 s apart.

### M4: Batch Processing Manager ✅ (2026-12-01): Module 4, FR4.1–FR4.6
Backend `routers/batches.py`: `POST /batches` (name), images uploaded with `batch_id`, `POST /batches/{id}/start`
(queues all uploaded images with one timestamp, so the queue orders them by id = submission order),
`GET /batches/{id}` (counts, percent, images with queue positions), `GET /batches` (recent 20).
Frontend `pages/BatchPage.jsx`: batch name, multi-file drop zone, per-file browser checks, **rejected files
listed with reasons** (FR4.2), per-file upload progress, Start Batch → live page `/batch/:id` with Total / Done /
Processing / Queued / Failed cards, progress bar, queue table with position and **View Results** (FR4.6); polls
every 1.5 s while active (FR4.3). Guest limit counts each image (FR3.9); after a 429 the remaining files are
listed as rejected. A failed image never stops the batch (FR4.5, tested).

### M5: Results Comparison Viewer ✅ (2026-12-01): Module 5, FR5.1–FR5.4
`pages/ComparePage.jsx`: Original (left) and Enhanced with boxes (right); **one shared zoom/pan transform**
drives both panels (FR5.2): +/−/reset buttons with % readout, mouse-wheel zoom around the cursor (native
non-passive listener so the page doesn't scroll), drag to pan, keyboard (+, −, 0, arrows). Zoom 100–800%, and
the image can't be dragged out of view (`zoomAt` / `clampView`, unit-tested). Species legend (FR5.4).

### M7: Export and Report Manager ✅ (2026-12-01): Module 6, FR7.1–FR7.3
`GET /images/{id}/export` returns `hydrolens-result/1` JSON (image metadata, model version, summary,
`bbox_format`, detections) as a download named `<file>_detections.json`; the enhanced PNG is served with
`<file>_enhanced.png`. `pages/ExportPage.jsx`: summary card with thumbnail, file name and detections (FR7.1),
one-click Download PNG (FR7.2) and Download JSON (FR7.3), green success message (UI-5).

**Tests:** `backend/tests/test_batches_export.py` (5 tests: batch order/counts/failure isolation, validation and
privacy, guest limit per batch image, export content and file names, 24-hour guest deletion).
`frontend/src/test/viewers.test.jsx` (zoom keeps the cursor point fixed, zoom limits, pan clamping, slider,
highlight). **End-to-end in Docker:** a guest batch of 3 real UIEB images → positions 1, 2, 3 → all completed,
100%; JSON export downloaded with the right name and content.

### M6: Processing History and Archive ✅ (2026-12-03): Module 7, FR6.1–FR6.3 + retention rules
**Why the extras:** the committee asked how long a Researcher's history is kept; `docs/data_retention.md` answered
with a tiered design and proposed FR6.4–FR6.6 and REL-5. M6 implements that design, not only the grid.

**Backend** (`backend/app/routers/history.py`, Researchers only: Guests get 403 (FR1.5), other users' ids 404 (SEC-1))
| Endpoint | What it does |
|---|---|
| `GET /history` | Processed images (queued, processing, completed, failed; never-processed uploads are not history), **newest first**, page by page (24, max 60), filter `status=all/completed/failed/in_progress`, search `q` on file name (case-insensitive; `%` and `_` are literal). Each card: thumbnail, date, status, detections, **species counts**, batch name, failure reason, and whether the enhanced PNG is still cached (FR6.1, FR6.2) |
| `GET /history/usage` | Bytes used (all of the user's files), quota (10 GB), percent, **warning at 80%**, the retention settings (FR6.6) |
| `DELETE /history/{id}` | Deletes the item and every file; 409 while it is still queued or processing (FR6.5) |
| `GET /history/export` | **Whole history as a ZIP**: `history.json` (`hydrolens-history/1`, every item with detections) + per item `input.jpg`, `enhanced.png` (if cached) and `detections.json` (FR6.5) |
| View (FR6.3) | The card opens the existing result page `/results/{id}` (enhanced image + boxes) |

**Retention tiers** (`worker.cleanup_researcher_data()`, runs with the Guest clean-up every 10 min, logs every action, REL-4):
| Tier | Rule | Setting |
|---|---|---|
| Whole item | deleted after 5 years | `HISTORY_RETENTION_YEARS=5` |
| Enhanced PNG | deleted when not opened for 90 days; **rebuilt on the next View** from the kept 1024 px input (REL-5) | `ENHANCED_CACHE_DAYS=90` (timer restarts on every view: new `images.last_viewed_at`) |
| Original upload | deleted after 30 days (the 1024 px processed image stays); uploads never processed are deleted entirely | `ORIGINAL_RETENTION_DAYS=30` |
| Queued / processing | never touched | – |

Migration `9d3f6b21c8e4`: `images.last_viewed_at`, index `(user_id, created_at)` for fast paging over years, and
`original_path` / `enhanced_path` may now be empty after expiry. Ran on PostgreSQL in Docker; up/down/up checked on SQLite.

**Frontend** (`frontend/src/pages/HistoryPage.jsx`, mockup M6): 3-column card grid (thumbnail, name, ENHANCED /
FAILED badge, "22 Oct 2026 • 4 detections", species dots, View), search box (debounced), status filter, Load more,
storage bar + 80% warning, **Export all (ZIP)**, delete with an inline "Delete this image?" confirmation, empty
state with an Upload link, a short note explaining the retention rules, and the Guest lock screen.

**Tests:** `backend/tests/test_history.py` (11): order and card fields, privacy and Guest 403, paging/filter/search
(incl. literal `%` and `_`), View opens the full result, delete removes files and refuses queued items, ZIP
contents, usage and the 80% warning, all retention tiers at once (and idempotent), a recently viewed image stays
cached, **an expired enhanced PNG is rebuilt pixel-identical** (REL-5), busy images never cleaned.
`frontend/src/test/history.test.jsx` (8): helpers, card content, failed card, delete confirmation, Guest lock,
list + 80% warning + delete, and `/history` through the real app routes.
**End to end in Docker (PostgreSQL):** 3 uploads → history newest first, search, usage 6.4 MB, ZIP with JSON and
images, delete, Guest 403; screenshot of the page checked against mockup M6.

**Problem met:** a scripted edit silently failed to add the `HistoryPage` import in `App.jsx`; the unit tests
passed because they render the page directly, but the real app showed a blank screen. Found with the headless-Chrome
screenshot; fixed, and the new routing test now catches it.

### M6 level-ups (approved by the user, 2026-12-03)
| Upgrade | How |
|---|---|
| **Delete my account** (the retention design promised it) | `DELETE /auth/me` with the password again: deletes every image, result, file, batch and session, clears the refresh cookie, frees the username. Wrong password → 403 (the session stays) and counts toward the same 5-try lockout as sign-in; refused (409) while images are still queued. `pages/AccountPage.jsx` (`/account`, opened by clicking the name on the sidebar user card): account details, history size, a link to export first, and a danger zone that needs the password **and** a tick-box. Afterwards the sign-in screen says the account was deleted |
| **Dashboard statistics** | `GET /history/stats`: processed / enhanced / failed counts, total detections, average confidence, detections per species (all four, zeros included), images per day for the last 30 days. `components/HistoryStats.jsx` on the Researcher Dashboard: 4 stat tiles, **detections per species** as horizontal bars, each with its name and count (the SRS species colours are fixed by UI-4; the palette check showed orange/green are close for colour-blind readers, so identity is never colour alone), and **images per day** as a column chart (one series, no legend, clean axis ticks, hover or keyboard focus shows the value). Both charts have a "Show as table" view |
| **Select several cards** | Tick boxes on the cards (appear on hover, stay once something is selected); a sticky bar: "N selected", Select all shown, **Export selected** (`GET /history/export?ids=…`, a ZIP with only those items) and **Delete selected** with a confirmation (`POST /history/delete`; other users' ids look like missing ones (SEC-1), queued items are skipped with a reason, one bad id never blocks the rest) |

**Tests:** 5 backend (bulk delete with others'/busy/duplicate/unknown ids, selected export never includes another
user's items and rejects bad id lists, stats numbers and the 30-day window, account deletion removes everything
and frees the username, wrong password/Guest/queue/lockout rules) and 5 frontend (axis ticks, species bars
labelled, chart tooltip on keyboard focus, multi-select delete with a skipped item, account deletion flow).
**In Docker (PostgreSQL):** stats, selected export, bulk delete, wrong password 403, account deleted, login
afterwards 401. Screenshots of Dashboard, History with a selection, and Account checked. The test account used for
the end-to-end checks was deleted with the new endpoint, so no test data is left in the local database.

### Guest vs Researcher: making an account worth having (approved by the user, 2026-12-11)
Before this, a Guest could do almost everything, so there was little reason to register. Three changes,
built before the SDS presentation (branch `web/researcher-features`):
1. **Batch processing is Researcher-only (FR4.1).** The batches router uses `require_researcher`; Guests get
   403 and the Batch page shows what an account adds. Guests keep single-image processing (10 per hour).
2. **Guest results are kept on sign-up or sign-in (FR1.7).** The frontend sends the Guest token with
   `/auth/register` and `/auth/login`; `claim_guest_data` moves that Guest's images and batches to the account
   (`guest_id` cleared, so the 24-hour Guest clean-up skips them). Only a valid Guest token claims, only its own
   images, and a failed sign-in moves nothing. The result page tells Guests "Keep this result"; after sign-up the
   History page says how many results were saved.
3. **Species survey reports (FR4.7, FR6.7).** `app/reports.py`: each batch now returns a `summary` (detections
   per species, images showing each species, average confidence), shown as a card on the batch page;
   `GET /batches/{id}/report.csv` and `GET /history/report.csv` give one row per image with the count of each
   species (UTF-8 with BOM for Excel; cells that start like a formula are written as text).

Tests: 5 new backend tests (Guest 403 on batches, batch summary + CSV, history CSV, claim on register, claim on
login incl. forged/Researcher tokens) and 1 frontend test (Guest token sent on register). Checked in the
browser against a local API: guest upload → banner → register → result appears in History; batch species card.
SRS/SDS final copies updated to match: Table 2.1, use case diagram (Submit Batch and Download Species Report
on the Researcher side, Register/Login keep guest results), FR1.7, FR4.1, FR4.7, FR6.7, FE-1.6, FE-4.4,
FE-7.4, Fig 3.5 (Reports service) and Fig 3.8 (CSV download).

### Training run 3 stopped at epoch 7: BatchNorm statistics + FP16 overflow (2026-12-11)
Kaggle run (batch 12, LR 2e-4, GradNorm, alt2): mAP@0.5 rose 0.14 → 0.28 by epoch 4, PSNR 17.7 dB at epoch 3
(best fitness 0.518). At epoch 6 the training loss was normal but validation detection mAP was **0** while PSNR was
still 15.7, and at epoch 7 every batch overflowed (50 in a row, run stopped). Cause: the detection neck/head use
BatchNorm, whose running statistics change in the forward pass. Skipping a bad batch protected the weights but not
those statistics, so eval-mode detection broke (the enhancement decoder has no BatchNorm, so it kept working), and
the end-of-epoch check looked only at weights, so the broken epoch 6 was saved as last.pt. Fixes:
- BatchNorm statistics are saved before each batch and restored when the batch is skipped; a batch is also skipped
  if the statistics became non-finite.
- The end-of-epoch check covers weights **and buffers** of the model and the EMA model; an epoch whose detection
  mAP drops to 0 after it had been learning (≥ 0.05) is not saved.
- SS2D blocks run in FP32 while training (the classic Mamba FP16 overflow; T4 has no bfloat16). Inference stays FP16.
Tests: 2 new (FP32 SS2D under autocast, BatchNorm restore); CPU smoke run OK. **Rerun from scratch** (the epoch-6
last.pt is damaged): do not add the failed version's output as input.

### Training run 4 stopped at epoch 5: enhancement clamp blocked its own gradient (2026-12-12)
With the BatchNorm fix, detection kept improving (mAP@0.5 0.11 → 0.21 by epoch 4), but enhancement got worse
from epoch 0 (PSNR 15.8 → 11.6 → 12.1 → 10.7 → 9.2, train L1 0.08 → 0.3) and at epoch 5 every batch overflowed.
Cause: the decoder output was `(img + residual).clamp(0, 1)`. A clamp gives zero gradient to pixels outside [0, 1],
so once pixels drifted out, the loss could not pull them back; the drift grew until the un-normalised decoder
overflowed FP16. GradNorm read the rising enhancement loss as a slow task and raised w_enh to 1.5, speeding it up.
The same pattern is visible in run 3 (PSNR 17.7 at epoch 3, then falling). Fixes:
- straight-through clamp while training (value clamped as at inference, gradient passes); inference unchanged;
- the enhancement decoder runs in FP32 while training (inference stays FP16).
Tests: 1 new (43 passed); CPU smoke run OK. Rerun from scratch.

### SDS submission copy: Chapter 3 only (2026-12-12)
`FYP FINAL DOCXS/HydroLens_SDS_Chapter3 (final).docx` (+ preview PDF, 37 pages): same front pages, contents and
lists rebuilt for Chapter 3 only, then Plagiarism Report and References. Checked against Final Report Template Ch 3 /
Appendix C. Changes: class diagram (User end of owns/uploads 0..1 for guest rows; dependencies for Principal, Imaging,
Reports; note for FailureLimiter), ER diagram (same 0..1, label overlap), state diagram ("model error / store reason"),
training activity diagram redrawn with swimlanes and sequential steps as in the code. Table 3.5 is now "Starting
Training Configuration" with a Tuning row (final values go to the final report), so retuning cannot contradict it.
No Chapter 3 table crosses a page (only the 60-row abbreviations list). Diagram sources updated in
`SDS diagrams/black-and-white (draw.io)/`. The full Ch 1-3 SDS still repeats "AI" atop each abbreviations page.

### SDS Chapter 3 "final v2": merged review edits, corrected diagrams (2026-12-13)
`FYP FINAL DOCXS/HydroLens_SDS_Chapter3 (final v2).docx` (+ preview PDF, 36 pages); "(final)" left untouched.
An outside edit of the SDS (Downloads copy) was checked line by line against the code on `dev` / `ml/`.
- **Kept (true to the code):** worker logs errors with time + image ID (REL-4); results via GET /images/{id} (FR3.12);
  side-by-side viewer with synced zoom/pan + upload time remaining; "Fair two-stage comparison" row in Table 3.6
  (`scripts/train_cascade_yolo.py`); 42.7% called the initial test without retraining; fitness "based on PER-1, PER-2".
- **Reverted (wrong vs the code):** Guests can batch (batches are Researcher-only, 403); Reports / species CSV /
  keep-guest-results removed (`reports.py`, `report.csv` exist); typo "on the on the".
- **Citations:** the reference list was unnumbered, so [3]/[6]/[30]/[31] pointed nowhere. List numbered [1]-[19]; Chapter 3
  cites UIEB [3], EUVP/FUnIE-GAN [8], Mamba [9], VMamba [10], Mamba-2 [11], ResNet [12], GradNorm [13], Kendall [14],
  URPC [18], YOLOv8 [19]. Still uncited: [1], [2], [4]-[7] (user to decide keep/drop).
- **Diagrams:** 3.1 wider gaps, labels no longer cut, DB/file arrows from the whole backend panel; 3.4 new fitness;
  3.5 Image --uses--> ImageStatus (was reversed); 3.6 note moved off the class box; 3.7 alt (upload valid/invalid),
  par (worker vs polling), inner alt (success/error); 3.8 actor User, alt Researcher/Guest 403, alt valid/invalid file,
  par, alt success/error, CSV kept; 3.10 input-skip arrow into the last decoder block. Rejected suggestions: drop ZIP /
  storage use, rename BeforeAfter, drop Reports, add routers to 3.5, drop CSV.
- **Backbone text (3.3.5):** now says "hybrid VMamba backbone (FE-3.1)": ResNet-18 stages at 1/2-1/8, SS2D (Mamba-2) at 1/16, 1/32.
- **Code:** `train_unimamba.py` fitness targets 0.78 / 26 -> 0.787 / 22 (revised SRS PER-2 / PER-1). Only changes which
  epoch is saved as best.pt; ML tests 43 passed, 1 skipped.

### SDS v3: Chapters 3-5 for the first increment (~30%) (2026-12-13)
`FYP FINAL DOCXS/HydroLens_SDS_Chapter3-5 (v3).docx` (+ preview PDF, 57 pages); v2 left untouched. Follows the Final
Report Template (FA25) for Ch 4/5. Scope stated in Table 4.1: Module 1 and Module 2 complete; Module 3/3a/3b implemented
up to full training (size/speed verified); two-stage baseline trained and evaluated (FE-3b.5); web <-> model through the
Predictor interface with the placeholder. Modules 4-8 (except baseline results) left to the final report.
- **Ch 4 Implementation:** scope table; methodology (data, preprocessing, features, training, advanced techniques,
  deployment); 3 algorithms as pseudocode (upload validation, sign-in lockout, partial-supervision step with GradNorm);
  4.2 baseline results (UIEB test: raw 16.94 / gray-world 18.63 / FUnIE 18.21 dB; URPC test: YOLOv8s mAP50 0.787,
  FUnIE->YOLO 0.427; T4 speed table) + 2 grayscale training graphs from the Colab logs (FUnIE 40 ep, YOLOv8s ep 1-56
  of 80) + UniMamba status (training-run failures and fixes); security table; libraries/SDKs with pinned versions;
  3 UI screenshots (sign-in/register, Researcher upload, Guest rejected GIF + quota); deployment containers.
- **Ch 5 Testing:** suite totals from a fresh run today (backend 69 passed, frontend 41 passed, ML 43 passed + 1
  skipped: Windows symlink test); unit tables (12 model, 9 web), functional (Module 1, Module 2), decision tables
  (Guest limit, lockout, upload validation), integration (ownership, FIFO, Predictor, REL-2, REL-3, guest claim, Docker health).
- **Conflicts fixed:** Ch 3 no longer says results go to "Chapter 5 of the final report" (now Section 4.2 / final report);
  References -> Ch 6, Plagiarism -> Ch 7 (template order); duplicate datasets table dropped (Ch 4 cites Table 3.14);
  HTTPS note added to 4.6 (Ch 3 says HTTPS in deployment, local Docker serves HTTP); abbreviations added (AP, COCO,
  FP16, FP32, GIF, IP, SDK, SQL, XSS). "CI" avoided (it means Communications Interface in the abbreviations).
- Figures also saved in `FYP FINAL DOCXS/SDS v3 figures/`. Builder: scratchpad `build_v3.py` + `v3content.py`
  (session scratchpad, not kept). Screenshots taken from `dev` run locally on SQLite (ports 8010/5180).

### SDS v3.1: review fixes (2026-12-13)
`FYP FINAL DOCXS/HydroLens_SDS_Chapter3-5 (v3.1).docx` (+ preview PDF, 57 pages); v3 left untouched.
- Table 4.8 baseline row "without NMS" + note that NMS adds ~0.5 ms; Table 4.10 account-enumeration row is now
  "On sign-in, ..." with requirement "–" (registration does reveal a taken email; SEC-2 is stored passwords);
  Table 4.5 YOLOv8s "80 epochs (log kept for epochs 1–56)" (it did finish 80).
- REL-3 (SRS: completed results survive restart) no longer used for queue recovery: removed from Table 3.2, 3.3.4,
  Test 5.9 #5 and the Ch 5 summary; kept for the database volume (Table 4.12). Fig 4.4 text: "Ready" = Uploaded state.
- References rebuilt (28): Galdran corrected (JVCIR 2015) and moved to journals, YOLOv10n paper removed, D2Mamba moved
  to conference papers, added SSIM, UIQM, UCIQE, gray-world, FPN, PAN, focal loss, DIoU/CIoU, U-Net, VGG; all
  citations in Ch 3 renumbered, new ones cited in Ch 4. Still uncited here: [1] Szeliski, [2] Galdran, [4], [5],
  [11] (related work for Ch 1-2 of the full report).
- Abbreviations: removed unused HI, MIME, ROV, SMS, UX, CNN, LR, TAL; added FK, PK, RGB, TLS.
- Abstract rewritten (design + first increment, current numbers). Roll numbers confirmed correct by the user.
- Not changed (advice): keep PER-2 at 78.7% (76% would be below published YOLOv8 78.3% on URPC2020); no SRS edit for "Ready".

### Training run 5: no crash, but the model died at epoch 7 and froze (2026-12-13)
Kaggle Version #5 (commit 3747d29, all fixes in): ran the full 10.5 h, 108/120 epochs. Epoch 0 was the best start so
far (PSNR 18.0 dB, mAP 0.11); mAP rose to 0.29 by epoch 5 (best.pt, fitness 0.458), but val PSNR fell again
(18.0 → 16.2 → 15.1 → 13.2 → 10.5 dB) while the *training* L1 stayed low (~0.1), i.e. a train/val gap. At epoch 7–8 the
model broke (PSNR 4, mAP 0.06), and from epoch 11 to 107 every validation number was identical (PSNR 6.31 = black
output, mAP 0) and the gradient cosine was exactly 0.0: gradients were zero and the weights stopped changing. Most likely
the AMP loss scale collapsed to 0 after repeated overflow (GradScaler halves it on every inf gradient and 0 × 2 stays 0),
so every later step was a no-op. The epoch-6 collapse check did not fire (it needed mAP exactly 0 right after ≥ 0.05).
**~10.5 h of GPU quota spent on a dead model.** Do not resume from this last.pt. Next: inspect last.pt (loss scale,
weight/BN magnitudes) before changing anything, add a dead-training stop (frozen metrics / fitness collapse / loss scale
< 1), and test a short run (~15 epochs) before the next full run.

### Run 5 diagnosed from its last.pt: stem BatchNorm blow-up → FP16 overflow → loss scale 4.5e-13 (2026-12-13)
Inspected `ml/runs/unimamba_run5/last.zip` (the checkpoint) on CPU:
- AMP loss scale **4.5e-13** (starts at 65536): every gradient rounded to zero in FP16, so training froze (100 identical
  epochs). No non-finite weights, so the NaN guards never fired.
- ResNet **layer1 BatchNorm scales γ grew 13×** (2.8 → 39–41; running var up to 20,550); every other stem layer stayed near
  its ImageNet value. layer1 feeds the un-normalised enhancement decoder through a skip connection, and BN γ has no
  weight decay, so the enhancement loss kept scaling those features up until FP16 overflowed. The drifting running
  statistics also explain the train/val gap (training L1 ~0.1 while validation PSNR fell).
- GradNorm's own Adam state exploded (m = 7e5) and its weights hit the bounds within 3 epochs (both runs 4 and 5).
Fix, checked with a CPU stress test (enhancement training at 10-50x the real learning rate): freezing the stem
BatchNorm (first attempt, commit 60b879e) made it WORSE (features the decoder reads grew to ~400 vs ~5), so it was
replaced: the enhancement decoder now GroupNorms every backbone feature it reads (it gains nothing from larger
features; no running statistics, so no 256/640 px train/eval gap). The stress test could not reproduce run 5's
blow-up on CPU (it needs the full GPU setup), so the safety net is the new early stop: stop when the AMP loss scale
drops below 1, or when validation fitness stays below 60% of the best for 2 epochs (run 5 would have stopped at
epoch 8, not 10 h later); a suspicious epoch does not overwrite last.pt; loss scale and the largest stem BatchNorm
scale printed every epoch. GradNorm step 0.025 -> 0.002. Old checkpoints still load (decoder_norm defaults off;
training turns it on). Notebook: `MAX_HOURS` (1.5 h check first, then resume with 10.5). Tests pass; CPU training
+ resume OK. SDS text unaffected.

### Run 6 (1.5 h check): stopped itself at epoch 3, FP16 overflow elsewhere; losses moved to FP32 (2026-12-13)
Kaggle commit d56c36c. Epochs 0-2 learned (fitness 0.414 -> 0.456 -> 0.468, mAP50 0.148 -> 0.208, PSNR 14.1-16.0) and the
stem BatchNorm stayed at ImageNet size (max gamma 0.73-0.75), so the run-5 blow-up is fixed. But the AMP loss scale was
already 2 after epoch 0 (from 65536) and fell to 0.5 at epoch 3 iter 200 (an L1 spike to 0.39 just before); the new
guard stopped the run after 32 min instead of 10 h. CPU probe (FP32, real data, 60 steps): largest weight gradient 1.6,
largest activation gradient 0.1, no spikes, so the overflow comes from FP16 arithmetic, not from large gradients.
Fix: both losses now run in FP32 (outputs cast, autocast off: box areas, SSIM variances, VGG features), and every
overflow step prints which weights got inf/NaN gradients (first 20), so the next run names the culprit if any remain.

### Run 7 (1 h check, commit a16b983): healthy, 9 epochs, ready to resume (2026-12-14)
FP32 losses fixed the FP16 overflow: loss scale 65536-131072 the whole run (one normal back-off at epoch 6, head.box.weight).
Epoch 0 -> 8: mAP50 0.143 -> 0.400, PSNR 18.31 -> 20.90 dB (best 21.03 at epoch 7), SSIM 0.789 -> 0.878, fitness 0.507 ->
0.729 (best.pt = epoch 8). Stem BN gamma 0.73-0.75 throughout. 7.2 min/epoch -> ~13.3 h for the remaining 111 epochs
(10.5 h session + ~3 h). GradNorm at its bounds since epoch 4 (w_det 0.50, w_enh 1.50) while mAP still rises: to be checked
around epoch 30. Next: resume with this version's output as input, MAX_HOURS 10.5.

### Run 7, session 2 (10.5 h): epochs 9-85, stable; best fitness 0.838 at epoch 81 (2026-12-14)
No instability in 77 epochs: loss scale 65536-131072, ~1 normal FP16 back-off per 5 epochs (always head.box.weight), stem BN
gamma 0.69-0.73. Validation (EMA): mAP50 0.400 -> 0.538 (mAP50-95 0.290), PSNR 20.90 -> 21.83 dB (plateau ~21.85 since
epoch 45), SSIM 0.901. 8.2 min/epoch. GradNorm pinned at w_det 0.50 / w_enh 1.50 for the whole session (since epoch 4) while
the task-gradient cosines stay ~0 (no conflict): detection is under-weighted 3:1 and is the gap to the target (mAP50 0.78;
PSNR target 22 dB nearly met). Already above the FUnIE->YOLOv8s cascade (0.427) with fewer parameters, below plain YOLOv8s
on raw images (0.787). Remaining: epochs 86-119 (~4.7 h; mosaic off for the last 10), then automatic test-set scoring.
Decision for after the run: detection-weighting experiment (fixed weights, BO-10b ablation) vs. accepting the result.

---

## Documents

### SDS: Chapter 3 "Design and Architecture" (2026-12-04)
Written in the COMSATS final-report template (Chapter 3 = SDS). Built as a copy of the SRS file, so the cover,
styles and Chapters 1–2 are unchanged: `Desktop/FYP FINAL DOCXS/HydroLens_SDS_Chapter1-3.docx`. Plagiarism Report
and References moved to Chapters 4 and 5. The 11 diagrams are also saved as PNGs in `FYP FINAL DOCXS/SDS diagrams/`
for the SDS presentation.

| Section | Contents |
|---|---|
| 3.1 System Architecture Overview | Purpose; conceptual architecture (Fig 3.1); Table 3.1 technologies + security |
| 3.2 Architecture Style | Layered three-tier client–server (Fig 3.2); justification; interactions; design-patterns table |
| 3.3 Design Models | Activity: process an image, multi-task training (3.3, 3.4); class: web platform, UniMamba (3.5, 3.6); sequence: one image, batch (3.7, 3.8); image state machine (3.9); UniMamba architecture (3.10) + components, training config, ablation design tables |
| 3.4 Data Design | ER diagram (3.11); data dictionary for the 5 tables; detection JSON; file storage + retention; datasets/splits; model data structures |

Every diagram is drawn from the current code (models, routers, worker, `unimamba.py`), not from the old draft.
The backbone is described as a hybrid ResNet-18 stem + VMamba stages. Accuracy results are left for Chapter 5
(training pending). Diagram and build scripts are in the session scratchpad and are not kept in the repo.
The file asks Word to update fields on opening, which refreshes the table of contents and the figure/table lists.

### SDS / SRS final copies (2026-12-11)
`FYP FINAL DOCXS/HydroLens_SDS_Chapter1-3 (final).docx` and `HydroLens_SRS_Chapter1-2 (final).docx`, built from
the "(revised targets)" copies (originals untouched), plus `... (final) preview.pdf`.
- **Diagrams:** all 13 (use case, context, Fig 3.1–3.11) redrawn in black and white as editable draw.io files, with
  stereotypes («entity», «service», …) instead of colours. They are in `FYP FINAL DOCXS/SDS diagrams/black-and-white (draw.io)/`
  (one `.drawio` per figure, `HydroLens_SDS_all_diagrams.drawio` with every page, and PNGs). Content was brought up to
  date with the code: 2-direction alternating scan, GradNorm, LR 2e-4, batch 12, UIEB ×6, skipped non-finite steps,
  10.53 ms / 95.0 FPS, Manage History use case, User–Image "uploads" link.
- **Text aligned with the code and the revised targets:** BO-7 (accuracy and size, meets speed target), no
  "faster than two-stage" claims (the compiled two-stage pipeline is 118.6 FPS but 18.15 M parameters), EUVP named,
  Kaggle / Google Colab, Mamba-2 instead of "VMamba 1.0+", FR6.4–FR6.6, REL-5 and SEC-7 from `docs/data_retention.md`,
  Chapter 3 text and Tables 3.4–3.6, 12 abbreviations, reference venues (Mamba = COLM 2024, VMamba = NeurIPS 2024)
  and 6 missing references (FUnIE-GAN, Mamba-2, ResNet, GradNorm, Kendall et al., YOLOv8).
- **Layout:** every table that fits on one page is kept whole (rows can't split, rows stay together), so it moves to the
  next page as a block and the following heading comes after it. The two tables longer than a page (abbreviations,
  Table 2.5) flow with a repeated header row. Table of contents and lists refreshed by Word; stray blank last page removed.
- **Still for the user:** insert the current Turnitin report (Chapter 4 image), and decide on two references that the
  text never cites (YOLOv10n power insulators; degradation-aware deep unfolding).

### SDS presentation (2026-12-15)
`FYP FINAL DOCXS/HydroLens_SDS_Presentation.pptx` (+ preview PDF), restructured to the course's "SDS and 30% Implementation
Presentation Guideline": 26 main slides + 7 backup slides, SRS deck style, speaker notes on every slide.
- Main: title (December 2026); scope comments + solutions; SRS comments + solutions; system introduction (purpose, target
  users, key features); proposed solution (from SRS slides 2-3); system modules (10); design methodology (object-oriented);
  context diagram; conceptual architecture (Fig 3.1 with cross-cutting box); architecture mechanism (layered three-tier);
  use case, class (web, model), activity, sequence, state; ER; implementation overview; screens; key algorithms
  (pseudo-code of SDS Algorithms 1-3); APIs (own REST API so far, Modules 4-7 endpoints planned); testing techniques
  (unit, integration, system, black-box, white-box); selected test cases; conclusion; Q&A; live demo steps.
- Backup (after the demo): technologies, design patterns, UniMamba design, training design, security, baseline results,
  training problems runs 3-6. Run 7 results deliberately left out (kept for the 70% evaluation). No work-division slide (user).
- Large diagrams have a link "Full diagram: SDS Figure x, page n" to `HydroLens_SDS_Chapter3-5 (v3.1) preview.pdf`; the
  link is relative, so the deck and that PDF must stay in the same folder.
- **Roles and exports aligned with the SDS (2026-12-15, user review):** the deck used the old context, use case and
  Fig 3.1 diagrams. Redrawn to the SDS roles (Guest: 24 h, single images, 10 per hour, PNG/JSON, results kept on
  sign-up; Researcher: batches, species CSV reports, history with ZIP/CSV export) and saved as
  `fig2_1_use_case (updated roles)`, `fig2_9_context (updated roles)` and `fig3_1_conceptual (cross-cutting, updated
  roles)` (.png + .drawio) in `SDS diagrams/black-and-white (draw.io)/`; originals kept. Slides 4, 6, 8, 11, 15, 17, 18
  and 21 now name all four export formats (PNG, JSON, CSV, ZIP) and mark batches as Researcher-only. Slide 3 (SRS
  comments) now shows only the two comments the user asked for: table formatting and history retention.
- Activity diagram Fig 3.3 also fixed: the user lane said "Researcher / Guest" with "(or Start Batch)", so it read as if
  a Guest could run a batch. Now "Select one image (Guest) or a batch of images (Researcher only)" and "Click Process
  Image (Researcher only: or Start Batch)"; saved as `fig3_3_activity_process (updated roles)` and used on slide 14.
  The SDS Word file still has the old Fig 3.3 (and old Figs 2.1, 2.9, 3.1): replace them by hand if wanted.
- Note: the main checkout's backend is older than the SDS (Guests can still create batches, no CSV endpoints); the SDS
  roles are implemented on branch `web/researcher-features` (commit 5d99f4a), which is not merged yet.


### Demo rehearsal (2026-12-15)
- Web code with the SDS roles is already on `dev` (205729e, pushed); `ml/unimamba` lacks it, so no merge was done.
  Docker stack rebuilt from a `dev` worktree (project `docker`, same DB volume, migrations at head 9d3f6b21c8e4).
- Full demo script checked in the browser, all passing: Guest upload + quota counter, GIF rejected in the browser,
  text-renamed-to-.jpg rejected by the server, process -> dashboard, compare, PNG/JSON export; Guest batch/history -> 403
  with a "needs an account" page; register from Guest keeps the result; named batch (bad file rejected alone, 4/4 done),
  batch CSV, history CSV, ZIP export.
- Notes for the live demo: stub finishes a batch in ~1 s (progress barely visible); use real UIEB photos, not synthetic
  ones; dismiss old upload errors (x) between steps; email check rejects `.test` domains.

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

## Session notes (December 2026)

- 2026-12-15: main folder switched to `dev` for the SDS demo (Docker already runs this code). Unsaved ML-branch notes
  (SDS deck fixes, demo rehearsal) are in `git stash` on `ml/unimamba`: `git switch ml/unimamba` then `git stash pop`.
- 2026-12-16: sequence diagrams Fig 3.7 and 3.8 redrawn with activation bars on every lifeline (wider spacing, shorter labels),
  saved as "fig3_7_seq_process (activation bars)" and "fig3_8_seq_batch (activation bars)" (.png + .drawio) in SDS diagrams.
  Edited Fig 3.6 (UniMamba class diagram) checked against ml/unimamba code: correct.
- 2026-12-16: deck (user's Downloads copy, 25 -> 28 slides) saved as Downloads/"HydroLens_SDS_Presentation (updated).pptx":
  activity and sequence diagrams now one per slide (4 slides, sequence ones use the activation-bar figures), new slide 22
  "Developed Module 8: Two-Stage Baseline" (FUnIE-GAN 18.21 dB / 0.775; YOLOv8s 78.7% -> 42.7% after FUnIE; 18.15 M, 84.7 FPS).
- 2026-12-16: one-slide "Evidence: Baseline Training" (FUnIE-GAN + YOLOv8s training curves, where the proof is) saved as
  Downloads/"Baseline Training Evidence (slide).pptx" for the user to paste in; curves also copied to Downloads as PNGs.
  Open point: YOLO curve ends near epoch 57 while slides say 80 epochs; check the Kaggle run.

### Run 7, session 3 (4.8 h): epochs 86-119 done; final test scores (2026-12-14 run, logged 2026-12-26)
Stable (loss scale 65536-131072, ~1 FP16 back-off per 5 epochs). Validation mAP50 slowly fell after the session-2 peak
(0.536 at epoch 86 -> 0.508 at epoch 119; mosaic off from epoch 110), PSNR flat at 21.86. best.pt stays epoch 81
(fitness 0.838). GradNorm pinned at w_det 0.50 / w_enh 1.50 for the whole run.

| Test set | UniMamba (best.pt) | Target | Baseline |
|---|---|---|---|
| UIEB PSNR / SSIM (90 pairs) | **22.31 dB / 0.899** (UIQM 3.096, UCIQE 0.386) | >= 22 dB ✅ | FUnIE-GAN 18.21 / 0.775; gray-world 18.63 / 0.807 |
| URPC mAP@0.5 (800 images) | **0.567** (mAP@0.5:0.95 0.306; P 0.732, R 0.495) | 0.787 ❌ | FUnIE -> YOLOv8s 0.427; YOLOv8s on raw 0.787 |
| Per class AP@0.5 | holothurian 0.499, echinus 0.692, scallop 0.471, starfish 0.607 | | |
| Size / speed (T4, fp16, compiled + NMS) | **7.07 M, 11.70 ms, 85.4 FPS** | <= 8 M, >= 80 FPS ✅ | two-stage 18.15 M, 117.5 FPS compiled |

Also confirmed: YOLOv8s baseline ran 56 epochs (early stopping), not 80 (fix "80 epochs" in slides/report).
Gap: detection only. Recall (0.495) is the weak part; detection was weighted 3:1 below enhancement all run.
Fine-tuning from best.pt needs a new `--init` option (train_unimamba.py only resumes from last.pt today).
- 2026-12-26: detection fine-tune prepared on `ml/unimamba` (commit e8414fd, pushed 2026-12-26):
  `train_unimamba.py --init <best.pt>` starts a new run from a checkpoint's EMA weights and design (fresh optimiser and
  LR schedule; ignored once the new run has its own last.pt), new test (ML suite 45 passed, 1 skipped), notebook 03
  step 3b: 30 epochs from run 7 best.pt, fixed w_det 1.5 / w_enh 0.5, LR 5e-5, warm-up 300, then test scoring as row
  `unimamba_ft_det`. Cell also in Downloads/"Kaggle cell - Step 3b detection fine-tune.txt".
  Fine-tune batch set to 12 (as run 7, commit after e8414fd).
- 2026-12-26: run 7 best.pt (epoch 81, fitness 0.838, 7.07 M, scan alt2) downloaded by the user (Kaggle named it best.zip) and checked: loads, runs on CPU. Kept at backend/models/unimamba_best.pt (ignored by git: *.pt).
- 2026-12-26: **UniMamba connected to the web app** (on `dev`, with `ml/unimamba` merged in; not committed yet).
  `backend/app/inference/unimamba.py` `UniMambaPredictor`: one pass on the upload letterboxed to 640 (as in training),
  boxes mapped back to the upload's pixels, and the enhanced image returned at full size by upsampling the network's
  residual colour correction and adding it to the original pixels (detail kept). `MODEL_BACKEND=unimamba` (Docker
  default now), `MODEL_CHECKPOINT` (default `backend/models/unimamba_best.pt`, shipped in the image), `MODEL_CONF` 0.25.
  Docker backend image: CPU-only torch 2.13 / torchvision 0.28 + `ml/hydrolens_ml`. 3 new backend tests
  (`test_unimamba_predictor.py`, skipped without torch, so CI's backend job skips them; 3/3 pass in the container);
  local backend suite 69 passed, 1 skipped. Browser check: Guest upload of URPC test 000001 -> 9 detections (echinus
  88/85/76%...), 0.75 s, model `unimamba-epoch81`; UIEB 10139 (manatee) -> no detections, haze removed.
  Real test photos for the demo copied to Downloads/HydroLens demo files/5_real_underwater_photos.
  Note: detections at 0.25-0.40 include some false positives on dark rock holes; raise MODEL_CONF if wanted.
  CI fix: ml/tests/test_cascade.py imported yaml before skipping without ultralytics (CI's CPU job has no PyYAML -> collection error). Clean CI-like venv: 43 passed, 3 skipped.

### Completeness audit against the SRS (2026-12-26)
Done: BO-1, BO-2/PER-1 (22.31 dB / 0.899), BO-4/PER-3 (7.07 M, 85.4 FPS), BO-5, BO-6, SI-1..SI-5, all web modules,
REL-2..REL-4, USE-1, USE-2, SEC-1..SEC-5, SEC-7, POR-3 (CPU serving), BO-9 partly (vs the plain cascade).
Not done yet:
- BO-3/PER-2: mAP@0.5 0.567 vs 0.787 (fine-tune step 3b running).
- PER-4: the fine-tuned cascade (`funie_then_yolo_ft`, notebook step B) was never run; it may beat 0.567.
- Final comparison table: baseline detection rows missing on Kaggle (`eval_detection not found`).
- BO-10 ablations (a) separate backbones, (b) weighting fixed/uncertainty vs GradNorm, (c) no skips: not run.
- BO-11 failure cases: not done (can run locally on CPU, datasets are on the laptop).
- REL-1 (100-image run), REL-5 with the real model, PER-5/PER-7 measurements, POR-2 browsers: not measured.
- SEC-6 HTTPS: nginx serves port 80 only.
- POR-1 deployment guide (30 min), USE-3 user test (5 people): not done.
- Final report chapters (implementation, results, testing), dev -> main release.
- 2026-12-26: laptop-side SRS items (not committed yet):
  - **BO-11 failure cases** `ml/scripts/failure_cases.py` -> `docs/failure_cases.md` (+ figures in docs/figures/).
    Reproduces the Kaggle test PSNR exactly (22.31 dB). Detection gap = small objects: recall 0.34 under 32 px
    (62% of test objects) vs 0.74 medium / 0.84 large; crowded images (>15 objects) 0.38; species confusion rare
    (12 misses, 26 wrong boxes); 96% of wrong boxes are on background. Enhancement: dark scenes stay too dark
    (darkest third 21.5 vs 22.7 dB), strong casts only partly removed, 8/90 below the raw input.
  - **NFR checks** `backend/scripts/nfr_check.py` -> `docs/nfr_results.md`: REL-1 100/100, PER-7 0 failed requests
    (5 users), model 635 ms/image on CPU, REL-5 regenerated PNG pixel-identical.
  - **SEC-6 HTTPS**: nginx template (`docker/nginx.conf.template`), self-signed cert made on first start
    (`docker/gen-cert.sh`, certs volume), http:3000 -> https:3443 redirect, HSTS, `COOKIE_SECURE=true`; TLS 1.3 and
    login/refresh over HTTPS checked. `.gitattributes` keeps *.sh / *.template LF.
  - **POR-1** `docs/deployment_guide.md`; README Docker section; `.env.example` MODEL_BACKEND=unimamba.
  - Open: POR-2 (Edge/Firefox by hand), USE-3 user test, POR-1 timing, model weights need a download location
    for new deployers (not in git).
- 2026-12-26: detection fine-tune (`unimamba_ft_det`, fixed w_det 1.5 / w_enh 0.5, LR 5e-5) through epoch 16 of 30:
  val mAP50 0.498-0.528 (best fitness 0.826 at epochs 3/5/8), never back to run 7's 0.539; PSNR drifting down
  21.80 -> 21.43. Not better than run 7 best.pt (fitness 0.838) -> recommended stopping it to save GPU hours for
  the fine-tuned cascade baseline (PER-4). Negative result for the report: more detection weight does not close
  the gap, consistent with the failure analysis (small objects, resolution-limited, not loss-balance-limited).
  Web app keeps run 7 best.pt.
- 2026-12-26: fine-tune stopped by the user (not better than run 7). Next on Kaggle: Step B fair cascade
  (`train_cascade_yolo`, cell already in notebook 03, RUN_FAIR_CASCADE=True) -> row `funie_then_yolo_ft` (PER-4).
  Copy of the cell in Downloads/"Kaggle cell - Step B fair cascade baseline.txt".
