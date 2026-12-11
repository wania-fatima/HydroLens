# HydroLens: brief for the supervisor (December 2026)

**Purpose:** report where the project stands, raise four target issues found in Phase 1 with a proposed fix for each,
answer the scope-evaluation comments, and ask for five decisions (last section).

---

## 1. Where we stand

| Part | Status |
|---|---|
| SRS + SDS (Chapters 1–3, 11 diagrams) | Done |
| Web platform: all 7 modules, 64 backend + 40 frontend tests, CI, Docker | Done (uses a placeholder model until UniMamba is trained) |
| Baselines: FUnIE-GAN (enhancement), YOLOv8s (detection), two-stage cascade, speed benchmark | Done, measured on a Kaggle T4 |
| UniMamba: model, fast Mamba-2 scan, losses, training and evaluation scripts, 39 ML tests | Built; **speed and size targets already met** (75.5 FPS, 7.06M params) |
| UniMamba training, ablations, final evaluation | Next |

---

## 2. Four issues with the SRS targets, and what we propose

### Issue 1: the detection target (78% mAP@0.5) is already met by the baseline
Our YOLOv8s gets **78.7%** on URPC2020 test. Published papers report plain YOLOv8 at about **78.3%** on URPC2020 and
improved YOLOv8 variants at **79–81%** (citations to be checked before the report). So our baseline is in line with
published work. But a target the baseline already meets cannot show that UniMamba is better.

**Proposal:** committed target = **match YOLOv8s (≥ 78.7%) with fewer than 12M parameters while also enhancing the
image**; stretch target = **≥ 80%**. (Note: URPC2020 has no official public test split, so published numbers are a
range, not an exact comparison.)

### Issue 2: the first two-stage baseline was unfairly weak
Putting FUnIE-GAN in front of YOLOv8s dropped mAP from 78.7% to **42.7%**. The main reason is domain shift: YOLO was
trained on raw images and tested on enhanced ones. An examiner could call this baseline unfair.

**What we did:** a **fair two-stage baseline** (`ml/scripts/train_cascade_yolo.py`). YOLOv8s is fine-tuned on
FUnIE-GAN-enhanced URPC training images with the same training recipe, then tested on enhanced test images. Both
cascade rows will be reported: the plain one shows the problem, the fine-tuned one is the baseline UniMamba must beat.

### Issue 3: 26 dB PSNR is not realistic as a committed target
FUnIE-GAN gets **18.2 dB** on UIEB test (in line with published FUnIE-GAN results); even a simple gray-world colour fix
gets 18.6 dB. The 26 dB models cited in the SRS (DGNet 25.62 dB, MuLA-GAN 25.59 dB) do **enhancement only**, while
UniMamba shares its backbone with detection; the SRS itself (1.3) notes the two tasks can conflict.

**Proposal:** committed target = **≥ 21 dB PSNR / ≥ 0.82 SSIM** (about +3 dB over FUnIE-GAN); stretch target = 26 dB.

### Issue 4: UniMamba meets the speed target, but the compiled two-stage pipeline is still faster
With every model compiled (`torch.compile`, same T4), the CNN baselines gained more from compilation than the Mamba
blocks did: the two-stage pipeline runs at **118.6 FPS**, the first UniMamba design at **82.0 FPS** (both without NMS).
We then made each Mamba block scan in 2 directions instead of 4, alternating rows and columns between blocks. The
parameters are the same and every block still sees the whole image. UniMamba now runs at **99.7 FPS (95.0 with NMS)**,
18% faster. That is 46% above the 65 FPS target (PER-3), but still about 16% below the compiled two-stage pipeline.
A smaller Mamba state gave only 2.5% more, so we kept full capacity. UniMamba's clear wins are **size** (7.06M vs
18.15M; the two-stage pipeline breaks the < 12M limit) and **one model for two tasks**.

**Proposal:** speed target = PER-3 (> 65 FPS with NMS, met with a large margin); report the gap to the two-stage
pipeline openly.

### Proposed targets at a glance

| Target | Committed | Stretch |
|---|---|---|
| Enhancement, UIEB test | ≥ 21 dB PSNR, ≥ 0.82 SSIM | 26 dB |
| Detection, URPC2020 test | ≥ 78.7% mAP@0.5 (= YOLOv8s) | ≥ 80% |
| Size and speed (T4) | < 12M params, > 65 FPS incl. NMS (**met: 7.06M, 95 FPS**) | – |
| Main claim (PER-4) | One model beats the **fair** two-stage baseline on accuracy and size, within the 65 FPS target | match its speed |

---

## 3. Why UniMamba

| Model (Kaggle T4, FP16, batch 1, 640 px, all compiled, 2026-12-11) | Outputs | Params | FPS |
|---|---|---|---|
| FUnIE-GAN | enhanced image | 7.02M | 196 |
| YOLOv8s (no NMS) | detections | 11.13M | 303 |
| Two-stage: FUnIE-GAN → YOLOv8s (no NMS) | both | 18.15M | 119 |
| UniMamba, first design (4 scan directions, no NMS) | both | 7.06M | 82 |
| **UniMamba, final design (2 alternating directions, no NMS)** | **both** | **7.06M** | **99.7** |
| **UniMamba, final design (+ NMS)** | **both** | **7.06M** | **95.0** |

1. **One network, two outputs.** It needs 61% fewer parameters than the two-stage pipeline (7.06M vs 18.15M) and
   is the only model in the comparison that gives both outputs within the SRS limits (< 12M params, > 65 FPS).
2. **Enhancement cannot hurt detection.** Detection reads the backbone features of the raw image, never the enhanced
   image, so the cascade's collapse (78.7% → 42.7%) cannot happen by design.
3. **Global context at linear cost.** Mamba (a state-space model) sees the whole image like a transformer, but its
   cost grows linearly with the number of pixels, not quadratically. That matters underwater, where haze and colour
   cast affect the whole scene.
4. **Fast without custom CUDA code.** We replaced the original Mamba scan with a Mamba-2 (SSD) formulation in plain
   PyTorch: the Mamba blocks went from 370 ms to 20.5 ms on the T4 (18× faster), so the model runs anywhere PyTorch
   runs, including a CPU web server.

**What we do not claim:** UniMamba is not faster than YOLOv8s alone (which only detects), nor than the compiled
two-stage pipeline (119 vs 100 FPS). The claim is: both outputs from one model that is 61% smaller, within the SRS
speed target, with detection that enhancement cannot damage.

---

## 4. Answers to the scope-evaluation comments

**"Detail whether dynamic weighting (e.g. GradNorm) or uncertainty loss is used to prevent the restoration task from
cannibalizing species detection features."**
- **GradNorm** (Chen et al., 2018) is the default. After every few training steps the two task weights are adjusted
  so neither task's gradient dominates the shared backbone.
- **Uncertainty weighting** (Kendall et al., 2018) and **fixed 1 : 1 weights** are trained as ablations, for a
  three-way comparison.
- **We measure it, not only claim it:** every 200 steps the cosine similarity between the detection and enhancement
  gradients is logged for each shared stage. A negative value means the tasks pull the shared weights in opposite
  directions.
- **Proof by ablation:** a detection-only model is trained for the same number of iterations. If the shared model's
  mAP matches it, restoration did not cannibalize detection.
- **By design:** the detection branch never sees the enhanced image (Section 3, point 2).

**"State explicit VRAM mitigation strategies (mixed precision, gradient checkpointing)."**
- Mixed precision (FP16 autocast + loss scaling), on by default.
- Gradient checkpointing of the Mamba blocks (`--grad-checkpoint`): only the Mamba blocks are recomputed in the
  backward pass, because they hold the largest activations; BatchNorm layers are not recomputed.
- Gradient accumulation (`--accum N`): a large effective batch on a small GPU.
- The Mamba-2 scan never builds the large (length × channels × state) tensor: in the T4 speed benchmark, memory for
  the Mamba blocks fell from 734 MB to 170 MB.
- Enhancement batches run at 256 px; detection batches run at 640 px.
- A memory script measures peak VRAM in each mode (fp32 / amp / amp + checkpointing) for the report table.

**"Explain how batching handles disjoint datasets (UIEB vs URPC)."**
- No image has both a clean reference and fish boxes, so training uses **partial supervision**. Each step takes one
  URPC batch (detection loss only) and one EUVP + UIEB batch (enhancement loss only). The two weighted losses are
  combined into one backward pass, and both tasks update the shared backbone.
- One epoch is one pass over URPC. The enhancement loader cycles endlessly, so the different dataset sizes don't
  matter.
- UIEB-train is repeated 6 times in the enhancement mix. Otherwise EUVP would be 94% of the pairs, while the test set
  is UIEB.

---

## 5. Decisions we need from you

1. **Targets:** may we use the committed / stretch targets in Section 2 and update BO-2, BO-3, PER-1 and PER-2 in
   the SRS?
2. **Baseline:** do you agree that the fine-tuned cascade (Issue 2) is the official two-stage baseline, with the plain
   cascade also reported?
3. **Knowledge distillation:** SRS SI-5 says Ultralytics YOLO is used only for evaluation, not at runtime. May our
   trained YOLOv8s act as a *teacher during training only* (UniMamba learns from its predictions; YOLO is never part of
   the deployed system)? This is a common way to gain 1–3 mAP points.
4. **No-Mamba ablation:** it is not in the SRS. May we add it (the same model with plain convolution blocks instead of
   Mamba)? It is the most direct evidence that Mamba itself helps.
5. **Speed:** is meeting PER-3 (> 65 FPS, met) enough, or must UniMamba also beat the compiled two-stage pipeline
   on speed (119 FPS)? The second may need a lighter model, which can cost accuracy.
6. **Published comparisons:** is it acceptable to compare with published URPC2020 / UIEB numbers as a range, noting
   that papers use different splits, while the main comparison stays against baselines we trained ourselves?
