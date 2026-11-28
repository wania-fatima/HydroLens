# Inference API contract

This is the fixed boundary between the model and the web app. Every model backend
(`stub` → `baseline` → `unimamba`) returns exactly this shape, so the frontend never
changes when the model is swapped. Source of truth: `backend/app/schemas/inference.py`.

## Result object

```json
{
  "image_id": 42,
  "width": 1024,
  "height": 576,
  "original_image_url": "/api/v1/images/42/original",
  "enhanced_image_url": "/api/v1/images/42/enhanced",
  "detections": [
    {
      "class_id": 1,
      "class_name": "echinus",
      "confidence": 0.91,
      "bbox": { "x1": 412.0, "y1": 230.5, "x2": 470.2, "y2": 289.0 }
    }
  ],
  "num_detections": 1,
  "avg_confidence": 0.91,
  "processing_ms": 84.3,
  "model_version": "unimamba-1.0"
}
```

## Rules

| Rule | Source |
|---|---|
| `width`/`height` are the **processed** size: longest side 1024 px, aspect ratio kept | FR3.5 |
| `bbox` is absolute pixels `x1,y1,x2,y2` in the processed image | FR7.3 |
| Classes, in this order: 0 holothurian, 1 echinus, 2 scallop, 3 starfish | LI-1 |
| Detections are already NMS-filtered | FR2.3 |
| `avg_confidence` is `null` when there are no detections (UI shows "No marine species detected.") | FR2.7 |
| Enhanced image is PNG at the processed resolution | FR7.2, CI-2 |
| Colours (frontend only): holothurian `#22c55e`, echinus `#f97316`, scallop `#3b82f6`, starfish `#eab308` | FR2.4, UI-4 |

## Model-side interface

`backend/app/inference/__init__.py`:

```python
class Predictor:
    version: str
    def predict(self, image_rgb: np.ndarray) -> tuple[np.ndarray, list[RawDetection]]
```

Input: H×W×3 uint8 RGB, already resized. Output: an enhanced image of the same size, plus detections
in the same pixel space. The backend converts these into the result object above.
