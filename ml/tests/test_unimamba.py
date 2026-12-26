"""CPU checks for UniMamba, its losses, augmentation and detection metrics (no datasets, no downloads).

    cd ml && python -m pytest -q tests/test_unimamba.py
"""
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from hydrolens_ml import det_metrics, paths
from hydrolens_ml.losses import (DetectionLoss, EnhancementLoss, GradNorm, UncertaintyWeighting, box_iou_pairs, ciou,
                                 focal_loss, quality_focal_loss, ssim_torch, task_aligned_assign, targets_to_xyxy,
                                 task_grad_stats)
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


def test_gradnorm_shrinks_the_task_with_the_larger_gradient():
    gn = GradNorm(2, alpha=1.5, lr=0.05)
    for _ in range(50):   # same learning progress, but detection's gradient on the shared layer is 4x larger
        gn.update([1.0, 1.0], [4.0, 1.0])
    w = gn.weights()
    assert w[0] < 1.0 < w[1] and abs(sum(w) - 2.0) < 1e-5     # weights move towards balance, sum stays 2
    assert 0.5 - 1e-6 <= min(w) and max(w) <= 1.5 + 1e-6      # but never beyond the bounds
    before = gn.weights()
    gn.update([float("inf"), 1.0], [1.0, 1.0])                 # an AMP overflow step is ignored
    gn.update([1.0, 1.0], [0.0, 1.0])                          # so is a task without gradient
    assert gn.weights() == before
    total = gn([torch.tensor(2.0), torch.tensor(3.0)])
    assert torch.isclose(total, torch.tensor(2.0 * w[0] + 3.0 * w[1]), atol=1e-5)
    l = torch.tensor([2.0, 3.0], requires_grad=True)
    total = gn([l[0], l[1]])
    gn.update([2.0, 3.0], [1.0, 2.0])     # the training loop updates the weights before the backward pass
    total.backward()                      # must not fail (regression: in-place change of the weights)


def test_gradnorm_favours_the_task_that_learns_more_slowly():
    gn = GradNorm(2, alpha=1.5, lr=0.05)
    gn.update([1.0, 1.0], [1.0, 1.0])                          # sets L(0)
    for _ in range(50):   # equal gradients, but detection's loss has halved and enhancement's has not moved
        gn.update([0.5, 1.0], [1.0, 1.0])
    w = gn.weights()
    assert w[1] > w[0]


def test_task_grad_stats_cosine_and_grads_untouched():
    shared = torch.nn.Linear(4, 4)
    x = torch.randn(8, 4)
    l1 = shared(x).sum()
    st = task_grad_stats([l1, 2 * l1], {"lin": list(shared.parameters())})["lin"]
    assert abs(st["cos"] - 1) < 1e-5 and abs(st["norm_enh"] - 2 * st["norm_det"]) < 1e-4
    st = task_grad_stats([l1, -l1], {"lin": list(shared.parameters())}, scale=2.0)["lin"]
    assert abs(st["cos"] + 1) < 1e-5                           # opposite pulls: cosine -1
    assert all(p.grad is None for p in shared.parameters())    # .grad not touched
    l1.backward()                                              # the graph is still usable for training


def test_gradient_checkpointing_gives_the_same_gradients():
    torch.manual_seed(0)
    m = UniMamba(pretrained=False).train()
    x = torch.rand(2, 3, 64, 64)
    grads = []
    for ckpt in (False, True):
        m.set_grad_checkpointing(ckpt)
        m.zero_grad()
        out = m(x)
        (out["enhanced"].mean() + sum(c.mean() + r.mean() + o.mean() for c, r, o in out["det"])).backward()
        grads.append([p.grad.clone() for p in m.stage4.parameters()])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-5)
    groups = m.shared_groups()
    assert set(groups) == {"stem", "stage4", "stage5"} and m.gradnorm_layer()[0] is list(m.stage5[-1].parameters())[0]


def test_two_order_scan_equals_separate_scans_and_alt2_model():
    from hydrolens_ml.models.backbone.mamba2 import Mamba2
    torch.manual_seed(0)
    m = Mamba2(64, d_state=16, headdim=32).eval()
    h, w = 5, 7
    u = torch.randn(2, h * w, 64)
    cols = lambda t: t.reshape(2, h, w, -1).transpose(1, 2).reshape(2, h * w, -1)          # noqa: E731
    uncols = lambda t: t.reshape(2, w, h, -1).transpose(1, 2).reshape(2, h * w, -1)        # noqa: E731
    with torch.no_grad():
        rows = m.forward_cross(u, h, w, ("row", "row_rev"))
        assert torch.allclose(rows, m(u) + m(u.flip(1)).flip(1), atol=1e-4)
        colz = m.forward_cross(u, h, w, ("col", "col_rev"))
        assert torch.allclose(colz, uncols(m(cols(u)) + m(cols(u).flip(1)).flip(1)), atol=1e-4)
        assert torch.allclose(m.forward_cross(u, h, w), rows + colz, atol=1e-4)      # four orders = both pairs
    fast = UniMamba(pretrained=False, scan="alt2").eval()
    assert [b.orders for b in list(fast.stage4)[1:]] == [("row", "row_rev"), ("col", "col_rev")]
    n = lambda mod: sum(p.numel() for p in mod.parameters())                              # noqa: E731
    assert n(fast) == n(UniMamba(pretrained=False))                                       # same weights, less work
    with torch.no_grad():
        out = fast(torch.rand(1, 3, 64, 96))
    assert out["enhanced"].shape == (1, 3, 64, 96) and len(out["det"]) == 3
    small = UniMamba(pretrained=False, scan="alt2", d_state=32)
    assert n(small) < n(fast)
    with pytest.raises(ValueError):
        UniMamba(pretrained=False, scan="diagonal")


def test_gradnorm_waits_for_warmup_and_never_switches_a_task_off():
    gn = GradNorm(2, alpha=1.5, lr=0.05, start=10)
    for _ in range(10):                                        # warm-up: weights stay 1, losses are averaged
        gn.update([2.0, 0.1], [9.0, 1.0])
    assert gn.weights() == [1.0, 1.0] and torch.allclose(gn.loss_avg, torch.tensor([2.0, 0.1]))
    for _ in range(500):                                       # a huge, lasting imbalance
        gn.update([2.0, 0.3], [9.0, 1.0])
    w = gn.weights()
    assert abs(w[0] - 0.5) < 1e-4 and abs(w[1] - 1.5) < 1e-4   # pushed to the bound, not to ~0
    assert torch.allclose(gn.l0, torch.tensor([2.0, 0.1]))     # reference = the warm-up average


def test_ss2d_runs_in_fp32_while_training_under_autocast():
    """FP16/BF16 overflow in the Mamba projections stopped a run at epoch 7: training runs the block in FP32."""
    from hydrolens_ml.models.backbone.ss2d import SS2DBlock
    seen = []
    blk = SS2DBlock(32, orders=("row", "row_rev"))
    blk.mamba.in_proj.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    x = torch.randn(1, 32, 4, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        blk.train()
        y = blk(x)
        assert seen[-1] == torch.float32 and y.dtype == x.dtype and torch.isfinite(y).all()
        blk.eval()
        blk(x)
        assert seen[-1] == torch.bfloat16  # inference keeps the fast autocast dtype


def test_batchnorm_statistics_are_restored_after_a_bad_batch():
    """A non-finite batch writes NaN into BatchNorm running stats during the forward pass; the trainer must
    put them back, and the end-of-epoch check must see broken buffers, not only broken weights."""
    from scripts.train_unimamba import all_finite, model_finite, norm_buffers
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4)).train()
    bufs = norm_buffers(net)
    assert len(bufs) == 2 and model_finite(net)
    saved = [b.clone() for b in bufs]
    net(torch.full((2, 3, 8, 8), float("inf")))
    assert not all_finite(bufs) and not model_finite(net)
    for b, s in zip(bufs, saved):
        b.copy_(s)
    assert all_finite(bufs) and model_finite(net)


def test_enhancement_output_clamped_but_gradient_passes_while_training():
    """A plain clamp gave zero gradient to out-of-range pixels, so enhancement drifted until it overflowed."""
    from hydrolens_ml.models.unimamba import EnhancementDecoder
    dec = EnhancementDecoder()
    torch.nn.init.constant_(dec.out.bias, 2.0)        # push every pixel far above 1
    img = torch.rand(1, 3, 64, 64)
    feats = [torch.randn(1, c, 64 // s, 64 // s) for c, s in ((64, 2), (64, 4), (128, 8), (192, 16), (384, 32))]
    dec.train()
    y = dec(img, *feats)
    assert y.max() <= 1.0
    torch.nn.functional.l1_loss(y, img).backward()
    assert dec.out.bias.grad.abs().sum() > 0           # the loss can pull the pixels back
    dec.eval()
    assert dec(img, *feats).max() <= 1.0


def test_decoder_normalises_backbone_features():
    """Run 5: the enhancement loss scaled the layer1 features up until FP16 overflowed and training froze.
    The decoder reads GroupNorm-ed backbone features, so it gains nothing from larger ones."""
    m = UniMamba(pretrained=False, decoder_norm=True).train()
    assert all(isinstance(n, torch.nn.GroupNorm) for n in m.decoder.norms)
    assert all(isinstance(n, torch.nn.Identity) for n in UniMamba(pretrained=False).decoder.norms)  # old checkpoints
    assert not m.stem.freeze_bn                                   # BatchNorm keeps learning (freezing made it worse)
    # scaling a backbone feature does not change the decoder's output (no reward for larger features)
    d = m.decoder.eval()
    img = torch.rand(1, 3, 64, 64)
    feats = [torch.randn(1, c, 64 // s, 64 // s) for c, s in ((64, 2), (64, 4), (128, 8), (192, 16), (384, 32))]
    torch.nn.init.normal_(d.out.weight, std=0.1)
    a, b = d(img, *feats), d(img, feats[0], feats[1] * 13, *feats[2:])
    assert torch.allclose(a, b, atol=1e-5)


def test_init_fine_tune_takes_design_and_weights_from_the_checkpoint(tmp_path):
    from scripts.train_unimamba import build_model, parse_args
    src = UniMamba(nc=4, depths=(1, 1), scan="alt2", pretrained=False, decoder_norm=True)
    cfg = {"nc": 4, "mamba": 2, "depths": [1, 1], "skips": True, "scan": "alt2", "d_state": None, "decoder_norm": True}
    torch.save({"config": cfg, "epoch": 81, "fitness": 0.838, "state_dict": src.state_dict()}, tmp_path / "best.pt")
    # the command line asks for another design (cross4, depths 2 2): the checkpoint's design wins
    a = parse_args(["--init", str(tmp_path / "best.pt"), "--out", str(tmp_path / "ft"), "--no-pretrained"])
    model, config = build_model(a)
    assert config == cfg
    for (k, v), w in zip(src.state_dict().items(), model.state_dict().values()):
        assert torch.equal(v, w), k
    # once the fine-tune has its own last.pt, --init is ignored (the run resumes from last.pt instead)
    (tmp_path / "ft").mkdir()
    (tmp_path / "ft" / "last.pt").write_bytes(b"")
    _, config = build_model(a)
    assert config["scan"] == "cross4" and config["depths"] == [2, 2]
