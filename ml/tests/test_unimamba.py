"""CPU checks for UniMamba, its losses, augmentation and detection metrics (no datasets, no downloads).

    cd ml && python -m pytest -q tests/test_unimamba.py
"""
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from hydrolens_ml import det_metrics, paths
from hydrolens_ml.losses import (DetectionLoss, EnhancementLoss, UncertaintyWeighting, box_iou_pairs, ciou,
                                 focal_loss, quality_focal_loss, ssim_torch, task_aligned_assign, targets_to_xyxy)
from hydrolens_ml.models.unimamba import UniMamba, flatten_det, make_anchors, postprocess


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return UniMamba(pretrained=False).eval()


def test_unimamba_outputs_and_size(model):
    x = torch.rand(2, 3, 128, 96)
    with torch.no_grad():
        out = model(x)
    assert out["enhanced"].shape == x.shape
    assert [tuple(c.shape) for c, _, _ in out["det"]] == [(2, 4, 16, 12), (2, 4, 8, 6), (2, 4, 4, 3)]
    assert all(r.shape[1] == 4 and (r >= 0).all() for _, r, _ in out["det"])   # box distances are positive
    assert [tuple(o.shape) for _, _, o in out["det"]] == [(2, 1, 16, 12), (2, 1, 8, 6), (2, 1, 4, 3)]  # objectness
    assert sum(p.numel() for p in model.parameters()) / 1e6 < 12            # PER-3 size target
    # the enhancement decoder starts as the identity, so early training cannot wreck the image
    assert torch.allclose(out["enhanced"], x)


def test_single_task_forward_skips_the_other_branch(model):
    with torch.no_grad():
        assert set(model(torch.rand(1, 3, 64, 64), tasks=("enhance",))) == {"enhanced"}
        assert set(model(torch.rand(1, 3, 64, 64), tasks=("detect",))) == {"det"}


def test_anchors_and_postprocess_format(model):
    with torch.no_grad():
        det = model(torch.rand(1, 3, 64, 64), tasks=("detect",))["det"]
    pts, st = make_anchors(det)
    assert len(pts) == 8 * 8 + 4 * 4 + 2 * 2 and pts[0].tolist() == [4.0, 4.0] and st[-1] == 32
    logits, boxes, obj = flatten_det(det)
    assert logits.shape == (1, 84, 4) and obj.shape == (1, 84) and (boxes[..., 2:] > boxes[..., :2]).all()
    preds = postprocess(det, conf=0.0)
    assert preds[0].shape[1] == 6 and len(preds[0]) <= 300


def test_iou_and_ciou():
    a = torch.tensor([[0.0, 0, 10, 10], [0, 0, 10, 10]])
    b = torch.tensor([[0.0, 0, 10, 10], [5, 0, 15, 10]])
    assert torch.allclose(box_iou_pairs(a[:1], b), torch.tensor([[1.0, 1 / 3]]), atol=1e-5)
    c = ciou(a, b)
    assert abs(c[0].item() - 1) < 1e-5 and c[1] < 1 / 3   # CIoU adds a centre-distance penalty


def test_targets_to_xyxy():
    t = torch.tensor([[0.0, 2, 0.5, 0.5, 0.25, 0.5]])
    assert targets_to_xyxy(t, 100)[0, 2:].tolist() == [37.5, 25.0, 62.5, 75.0]


def test_task_aligned_assign_picks_cells_inside_the_box():
    pts = torch.stack(torch.meshgrid(torch.arange(8.0), torch.arange(8.0), indexing="xy"), -1).reshape(-1, 2) * 8 + 4
    boxes = torch.cat([pts - 6, pts + 6], 1)                       # every cell predicts a 12 x 12 box around itself
    scores = torch.full((64, 4), 0.1)
    gt_box = torch.tensor([[16.0, 16, 40, 40]])
    fg, tbox, tscore = task_aligned_assign(scores, boxes, pts, torch.tensor([2]), gt_box, topk=5)
    assert fg.sum() == 5
    inside = ((pts > 16) & (pts < 40)).all(1)
    assert inside[fg].all()                                        # positives lie inside the ground-truth box
    assert (tbox[fg] == gt_box).all() and (tscore[fg, 2] > 0).all() and tscore[:, [0, 1, 3]].sum() == 0
    assert tscore[fg, 2].max() <= 1


def test_detection_loss_backward_with_and_without_boxes(model):
    m = UniMamba(pretrained=False).train()
    det = m(torch.rand(2, 3, 64, 64), tasks=("detect",))["det"]
    targets = torch.tensor([[0, 1, 0.5, 0.5, 0.4, 0.3], [1, 3, 0.3, 0.6, 0.2, 0.2]])
    loss, parts = DetectionLoss(4)(det, targets, 64)
    loss.backward()
    assert torch.isfinite(loss) and parts["box"] > 0 and parts["obj"] > 0
    assert all(torch.isfinite(p.grad).all() for p in m.head.parameters() if p.grad is not None)
    det = m(torch.rand(1, 3, 64, 64), tasks=("detect",))["det"]
    loss, parts = DetectionLoss(4)(det, torch.zeros(0, 6), 64)   # background-only image
    assert torch.isfinite(loss) and parts["box"] == 0


def test_enhancement_losses():
    x = torch.rand(2, 3, 32, 32)
    assert abs(ssim_torch(x, x).item() - 1) < 1e-5
    assert ssim_torch(x, torch.rand_like(x)) < 0.5
    loss, parts = EnhancementLoss(vgg=False)(x, x)
    assert loss.item() < 1e-5 and parts["l1"] == 0
    uw = UncertaintyWeighting(2)
    assert torch.allclose(uw([torch.tensor(1.0), torch.tensor(2.0)]), torch.tensor(3.0))  # starts as a plain sum


def test_det_metrics_perfect_and_empty():
    gt = torch.tensor([[0, 10.0, 10, 50, 50], [1, 60, 60, 90, 90]])
    pred = torch.tensor([[10.0, 10, 50, 50, 0.9, 0], [60, 60, 90, 90, 0.8, 1], [0, 0, 5, 5, 0.1, 0]])
    tp = det_metrics.match_predictions(pred, gt)
    assert tp[:, 0].tolist() == [True, True, False]
    r = det_metrics.summarize([(tp, pred[:, 4].numpy(), pred[:, 5].numpy())], [gt[:, 0].numpy()], 2, ("a", "b"))
    assert r["map50"] > 0.99 and r["map50_95"] > 0.99 and r["ap50_b"] > 0.99
    r = det_metrics.summarize([(np.zeros((0, 10), bool), np.zeros(0), np.zeros(0))], [gt[:, 0].numpy()], 2, ("a", "b"))
    assert r["map50"] == 0


def test_a_prediction_matches_one_box_only():
    gt = torch.tensor([[0, 10.0, 10, 50, 50]])
    pred = torch.tensor([[10.0, 10, 50, 50, 0.9, 0], [11, 11, 50, 50, 0.8, 0]])   # duplicate detection
    assert det_metrics.match_predictions(pred, gt)[:, 0].tolist() == [True, False]


def test_mosaic_boxes_follow_the_objects(tmp_path, monkeypatch):
    """Draw white squares, label them, augment: every output box must still cover a white square."""
    from hydrolens_ml.data import detection as det_data

    for split in ("train",):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "labels").mkdir(parents=True)
        for k in range(4):
            img = Image.new("RGB", (200, 150), (0, 0, 0))
            x0, y0 = 30 + 20 * k, 40
            ImageDraw.Draw(img).rectangle([x0, y0, x0 + 59, y0 + 49], fill=(255, 255, 255))
            img.save(tmp_path / split / "images" / f"{k}.png")
            cx, cy, w, h = (x0 + 30) / 200, (y0 + 25) / 150, 60 / 200, 50 / 150
            (tmp_path / split / "labels" / f"{k}.txt").write_text(f"{k} {cx} {cy} {w} {h}\n")
    monkeypatch.setattr(paths, "URPC_DIR", tmp_path)
    monkeypatch.setattr(det_data.paths, "URPC_DIR", tmp_path)
    for mosaic in (True, False):
        ds = det_data.MosaicDetectionDataset("train", size=128, mosaic=mosaic)
        for i in range(8):
            img, labels = ds[i % 4]
            assert img.shape == (3, 128, 128) and labels.shape[1] == 5
            assert ((labels[:, 1:] >= 0) & (labels[:, 1:] <= 1)).all()
            for cls, cx, cy, w, h in labels.tolist():
                x1, y1 = int((cx - w / 4) * 128), int((cy - h / 4) * 128)   # centre half of the box
                x2, y2 = int((cx + w / 4) * 128) + 1, int((cy + h / 4) * 128) + 1
                assert img[:, y1:y2, x1:x2].mean() > 0.6                    # white square under the box


def test_map_averages_only_classes_in_the_ground_truth():
    gt = torch.tensor([[0, 10.0, 10, 50, 50]])
    pred = torch.tensor([[10.0, 10, 50, 50, 0.9, 0]])
    tp = det_metrics.match_predictions(pred, gt)
    r = det_metrics.summarize([(tp, pred[:, 4].numpy(), pred[:, 5].numpy())], [gt[:, 0].numpy()], 4,
                              ("a", "b", "c", "d"))
    assert r["map50"] > 0.99   # classes b, c, d have no boxes: they do not pull the mean down (as in Ultralytics)


def test_focal_losses():
    logits = torch.tensor([4.0, -4.0, 0.0])
    t = torch.tensor([1.0, 0.0, 1.0])
    # confident and right costs far less than unsure: the focal term down-weights easy cells
    assert focal_loss(logits[:2], t[:2]) < 0.01 * focal_loss(logits[2:], t[2:])
    q = torch.tensor([0.7])
    assert quality_focal_loss(torch.logit(q), q) < 1e-6        # predicting the quality exactly costs nothing
    assert quality_focal_loss(torch.tensor([0.0]), q) > 0


def test_no_skips_ablation_model():
    full, plain = UniMamba(pretrained=False), UniMamba(pretrained=False, skips=False)
    n = lambda m: sum(p.numel() for p in m.decoder.parameters())  # noqa: E731
    assert n(plain) < n(full)
    with torch.no_grad():
        assert plain.eval()(torch.rand(1, 3, 64, 64), tasks=("enhance",))["enhanced"].shape == (1, 3, 64, 64)
