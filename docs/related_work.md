# HydroLens: published results to keep in view (checked 2026-12-11)

Every HydroLens target is defended against the numbers below. **Caveat for every row:** UIEB has no official test split
and URPC2020 has no public official test labels, so each paper uses its own split (and sometimes its own image size).
Published numbers are therefore a **range for context**; the binding comparison is against baselines we train and test on
our own split (FUnIE-GAN, YOLOv8s, the two cascades). Values marked (v) still need checking in the full paper before they go
into the report.

## 1. Underwater image enhancement, UIEB (PSNR dB / SSIM, higher is better)

| Model | Params | Speed (as reported) | UIEB PSNR / SSIM | Notes | Source |
|---|---|---|---|---|---|
| Raw input (ours) | – | – | 16.94 / 0.761 | our 90-image test split | progress.md |
| Shallow-UWnet | 0.22M | "10× faster" than larger models | 17.3–19.0 (differs by paper) | compressed model | [arXiv 2101.02073](https://arxiv.org/pdf/2101.02073v1) |
| FUnIE-GAN (ours) | 7.02M | 196 FPS, T4, 640 px, compiled | 18.21 / 0.775 | trained 94% EUVP | progress.md |
| FUnIE-GAN (in MuLA-GAN's table) | 7.02M | – | ~21.0 / 0.775 (v) | UIEB split of that paper | [arXiv 2312.15633](https://arxiv.org/html/2312.15633v1) |
| DualOadamNet | 0.31M | 85.3 FPS, 1080p | 23.16 / – | lightweight dual-branch | [doi 10.3390/ai7030088](https://doi.org/10.3390/ai7030088) |
| PIC-UIE | 9.5K | 181.9 FPS 1080p (RTX 4090); 29.5 FPS 1080p (Jetson Orin NX) | 24.14 / 0.922 | predicts image-adaptive corrections | [arXiv 2609.33318](https://arxiv.org/html/2609.33318v1) |
| Water-Net (in MuLA-GAN's table) | – | – | 24.36 / 0.885 | UIEB authors' model | [arXiv 2312.15633](https://arxiv.org/html/2312.15633v1) |
| MuLA-GAN | not given | not given | 25.59 / 0.893 | U-Net GAN + spatial/channel attention, 256 px, 800 random train / 90 test | [arXiv 2312.15633](https://arxiv.org/abs/2312.15633) |
| DGNet (L) | 0.7M | 26.3 FPS, 480p, RTX 3090 (small model) | 25.62 / 0.929 | UIEB-only T800/V90, crops 256→400 px, L1 + SSIM + CLAHE pseudo-label | [arXiv 2312.06999](https://arxiv.org/abs/2312.06999v3) |

**Lesson:** models with fewer than 1M parameters reach 23–25.6 dB when trained on UIEB alone. Size is not what limits
our 18 dB; the training distribution is (94% EUVP). A UIEB-only fine-tune stage is the planned fix.

## 2. Detection, URPC2020 (mAP@0.5, higher is better)

| Model | mAP@0.5 | Notes | Source |
|---|---|---|---|
| YOLOv8s (ours) | 78.7% | 11.13M params, 80 epochs, COCO start, our 800-image test split | progress.md |
| YOLOv8 (plain, in EPBC paper) | 78.3% | | [arXiv 2502.05788](https://arxiv.org/pdf/2502.05788) |
| EPBC-YOLOv8 | 79.0% | attention-improved YOLOv8 | [arXiv 2502.05788](https://arxiv.org/pdf/2502.05788) |
| YOLOv5s (in BG-YOLO's table) | 79.5%, 132 FPS | | [arXiv 2404.08979](https://arxiv.org/html/2404.08979v1) |
| Joint enhancement learning (multitask) | 79.93% | enhancement + detection | [ResearchGate 369697737](https://www.researchgate.net/publication/369697737_Joint_image_enhancement_learning_for_marine_object_detection_in_natural_scene) |
| YOLOv8-MU | 80.9% (80.4% in the preprint) | large-kernel + reparameterisation | [PMC11086134](https://pmc.ncbi.nlm.nih.gov/articles/PMC11086134/) |
| ALW-YOLOv8n | 82.1% | lightweight YOLOv8n variant (preprint) | [Research Square](https://www.researchsquare.com/article/rs-5417131/latest.pdf) |
| DLFE-YOLO | 84.4% (its baseline 82.8%) | YOLOv8-based | [Springer s44295-025-00088-x](https://link.springer.com/article/10.1007/s44295-025-00088-x) |

**Lesson:** published URPC2020 numbers span about 78–84%, and even the plain-YOLOv8 baselines differ by up to 5 points
between papers (split differences). Only same-split comparisons are fair.

## 3. Joint enhancement + detection

| Model | What it reports | Source |
|---|---|---|
| UnitModule (+YOLO) | +1.3% mAP on URPC2020 over its baseline; enhancement is a plug-in for detection, not scored on UIEB | [arXiv 2309.04708](https://arxiv.org/pdf/2309.04708) |
| BG-YOLO | enhancement branch guides detection; URPC2019/2020 mAP and FPS (v) | [arXiv 2404.08979](https://arxiv.org/html/2404.08979v1) |
| Dual-branch collaborative framework | +2.1% mAP50 over YOLOv8 on URPC (v) | [arXiv 2606.15857](https://arxiv.org/abs/2606.15857) |
| DPNet (joint perceptual learning) | joint enhancement + detection; efficiency on other datasets | [arXiv 2307.03536](https://arxiv.org/pdf/2307.03536) |

**Gap HydroLens fills:** these joint methods use enhancement to help detection and report detection mAP, but they generally
do not score their enhanced image on UIEB (PSNR/SSIM). HydroLens reports **both** from one network, both measured against
baselines trained on the same splits.
