# UniMamba failure cases (BO-11 / FE-8.3)

Model: run 7 `best.pt` (epoch 81, the model the web app serves). Produced by
`python -m scripts.failure_cases --weights ../backend/models/unimamba_best.pt` (ml/, CPU, ~15 min); full tables
and per-image CSVs in `ml/runs/failure_cases/`. The enhancement score reproduces the Kaggle test result exactly
(22.31 dB / 0.899), so the analysis is on the same model and the same test split.

## Summary

| | What goes wrong | How much | Why (evidence) | Future work |
|---|---|---|---|---|
| Detection | **Small objects are missed** | recall 0.34 for objects under 32 px (62% of all test objects) vs. 0.74 medium, 0.84 large | the finest detection level is 1/8 of the 640 input, so a 20 px scallop is 2-3 cells; scallops are mostly small (recall 0.37, the weakest species) | a 1/4-resolution detection level, higher input resolution, tiling large images |
| Detection | Crowded scenes | recall 0.62 with 1-5 objects, 0.56 with 6-15, **0.38 with more than 15** | crowded URPC images are the ones full of small scallops and urchins | same as above |
| Detection | Hazy / green-cast scenes with low visibility | recall 0.45 in the haziest third vs. 0.50 | turbid frames (top row of the figure) and strong green casts | more turbid training images; the shared enhancement features help only partly |
| Detection | Boxes on background (rocks, shadows, cables) | 96% of the 693 wrong boxes | dark rock holes look like urchins | higher confidence threshold in the app (precision 0.82 at 0.25) |
| Detection | Species confusion | **rare**: 12 misses and 26 wrong boxes of 6581 objects | when an object is found its species is almost always right | - |
| Enhancement | **Very dark scenes stay too dark** | darkest third 21.5 dB vs. 22.7 dB; worst image 12.3 dB (input 8.4 dB) | the model brightens less than the UIEB reference (figure, row 1) | brightness-aware loss or exposure augmentation |
| Enhancement | Strong cyan/green cast only partly removed | rows 2, 3, 6 of the figure | the colour is corrected toward neutral but less than the reference | more strongly tinted training pairs |
| Enhancement | Reference ambiguity | 8 of 90 images score below the raw input | e.g. row 4: the model brightens a deep-blue scene while the reference keeps it blue | report UIQM/UCIQE (no reference) next to PSNR |

Overall: enhancement is reliable (46 of 90 test images at 22 dB or more, median 22.0 dB); detection finds most
medium and large animals with the right species, and its gap to the 78.7% target is mainly a **small-object
problem**, not a classification or haze problem. This also explains why the scallop class (49% of the test
objects, mostly small) has the lowest AP (0.47).

## Enhancement (UIEB test, 90 pairs)

PSNR 22.31 dB (median 22.04, worst 12.32, best 36.23), SSIM 0.899; raw input 16.94 dB / 0.761.
Below 18 dB: 10 images; below 20 dB: 24; 22 dB or more: 46. Worse than the raw input: 8.

![Worst enhancement cases: input / UniMamba / reference](figures/failure_enhancement_worst.jpg)

*Worst six images by PSNR. Columns: input, UniMamba, UIEB reference.*

![Best enhancement cases](figures/failure_enhancement_best.jpg)

*Best three images, for comparison.*

## Detection (URPC2020 test, 800 images, 6,581 objects)

Web app setting (confidence 0.25, NMS IoU 0.6), matched at IoU 0.5: recall 0.490, precision 0.823.
61 of the 775 images with animals have none found.

| Species | objects | recall | precision |
|---|---|---|---|
| holothurian | 373 | 0.523 | 0.736 |
| echinus | 2048 | 0.651 | 0.863 |
| scallop | 3237 | 0.366 | 0.790 |
| starfish | 923 | 0.551 | 0.839 |

| Object size (640 px canvas) | objects | recall |
|---|---|---|
| small (< 32 px side) | 4073 | 0.336 |
| medium (32-96 px) | 2422 | 0.735 |
| large (> 96 px) | 86 | 0.837 |

![Worst detection cases](figures/failure_detection_worst.jpg)

*Six images with the most errors (at least 3 animals). Thick yellow = missed animal, cyan = correct box,
red = wrong box. Most are hazy frames where the animals are only a few pixels wide.*
