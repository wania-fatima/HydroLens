import numpy as np
from fastapi.testclient import TestClient

from app.inference import StubPredictor
from app.main import app


def test_health():
    r = TestClient(app).get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["database"] == "ok"
    assert body["model"].startswith("stub")


def test_stub_predictor_keeps_shape():
    img = np.random.randint(0, 255, (768, 1024, 3), dtype=np.uint8)
    out, dets = StubPredictor().predict(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert dets == []
