"""Training losses for UniMamba.

Enhancement (paired UIEB / EUVP batches):  L1 + (1 - SSIM) + VGG perceptual            (FE-3a.3)
Detection   (URPC2020 batches):            task-aligned assignment (TOOD), then              (FE-3b.3)
                                           box:        1 - CIoU
                                           species:    focal loss (Lin et al., 2017)
                                           objectness: quality focal loss (Li et al., 2020): the
                                                       target is the box's IoU-aware quality
Joint:      fixed weights, or learned uncertainty weighting (Kendall et al., 2018) for the ablation.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydrolens_ml.models.unimamba import det_scores, flatten_det, make_anchors


# ---------------------------------------------------------------- boxes
def box_iou_pairs(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """IoU of every box in a (n, 4) with every box in b (m, 4), xyxy -> (n, m)."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1)
    return inter / (area_a[:, None] + area_b[None] - inter + eps)


def ciou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Complete IoU of matching rows of a and b (n, 4), xyxy (Zheng et al., 2020)."""
    w1, h1 = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1] + eps
    w2, h2 = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1] + eps
    inter = ((torch.min(a[:, 2], b[:, 2]) - torch.max(a[:, 0], b[:, 0])).clamp(min=0)
             * (torch.min(a[:, 3], b[:, 3]) - torch.max(a[:, 1], b[:, 1])).clamp(min=0))
    iou = inter / (w1 * h1 + w2 * h2 - inter + eps)
    cw = torch.max(a[:, 2], b[:, 2]) - torch.min(a[:, 0], b[:, 0])          # enclosing box
    ch = torch.max(a[:, 3], b[:, 3]) - torch.min(a[:, 1], b[:, 1])
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((a[:, 0] + a[:, 2] - b[:, 0] - b[:, 2]) ** 2 + (a[:, 1] + a[:, 3] - b[:, 1] - b[:, 3]) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)


def targets_to_xyxy(targets: torch.Tensor, size: int) -> torch.Tensor:
    """[batch_idx, cls, cx, cy, w, h] normalised -> [batch_idx, cls, x1, y1, x2, y2] in pixels."""
    t = targets.clone()
    cxcy, wh = targets[:, 2:4] * size, targets[:, 4:6] * size
    t[:, 2:4], t[:, 4:6] = cxcy - wh / 2, cxcy + wh / 2
    return t


# ---------------------------------------------------------------- assignment
@torch.no_grad()
def task_aligned_assign(scores, boxes, points, gt_cls, gt_box, topk: int = 10, alpha: float = 0.5,
                        beta: float = 6.0, eps: float = 1e-9):
    """Task-aligned assignment for ONE image (Feng et al., 2021, TOOD).

    scores (A, nc) sigmoid class scores, boxes (A, 4) predicted xyxy, points (A, 2) cell centres,
    gt_cls (G,) long, gt_box (G, 4) xyxy. For each ground-truth box, the `topk` cells inside it with the
    best alignment score^alpha * IoU^beta become positives; a cell claimed by several boxes keeps the
    one it overlaps most. Returns fg (A,) bool, target boxes (A, 4), target class scores (A, nc) where a
    positive's score is its alignment, rescaled so the best cell of each box gets that box's best IoU.
    """
    A, nc = scores.shape
    G = len(gt_box)
    tbox, tscore = boxes.new_zeros(A, 4), scores.new_zeros(A, nc)
    fg = torch.zeros(A, dtype=torch.bool, device=scores.device)
    if G == 0:
        return fg, tbox, tscore

    inside = ((points[None] > gt_box[:, None, :2]) & (points[None] < gt_box[:, None, 2:])).all(-1)  # (G, A)
    iou = box_iou_pairs(gt_box, boxes).clamp(min=0) * inside
    align = scores[:, gt_cls].T.pow(alpha) * iou.pow(beta) * inside                                  # (G, A)
    top = align.topk(min(topk, A), dim=1).indices
    pos = torch.zeros_like(inside)
    pos.scatter_(1, top, True)
    pos &= inside & (align > 0)

    many = pos.sum(0) > 1                       # cells claimed by more than one box: keep the best IoU
    if many.any():
        best = iou.argmax(0)
        pos[:, many] = False
        pos[best[many], many.nonzero(as_tuple=True)[0]] = True

    fg = pos.any(0)
    gt_idx = pos.float().argmax(0)
    tbox = gt_box[gt_idx]
    align, iou = align * pos, iou * pos
    norm = (align * (iou.amax(1, keepdim=True) / (align.amax(1, keepdim=True) + eps))).amax(0)    # (A,)
    tscore[fg, gt_cls[gt_idx[fg]]] = norm[fg]
    return fg, tbox, tscore


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha: float = 0.25) -> torch.Tensor:
    """Sigmoid focal loss (Lin et al., 2017, RetinaNet) with 0/1 targets, summed."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return (a_t * (1 - p_t) ** gamma * ce).sum()


def quality_focal_loss(logits: torch.Tensor, target: torch.Tensor, beta: float = 2.0) -> torch.Tensor:
    """Quality focal loss (Li et al., 2020, GFL): focal loss for soft targets in [0, 1], summed.
    BCE towards the target, scaled by |target - p|^beta so easy, already-right cells count little."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (ce * (target - p).abs().pow(beta)).sum()


class DetectionLoss(nn.Module):
    """box (1 - CIoU) + species focal loss + objectness quality focal loss, each summed over the batch and
    divided by the number of positive cells (as in YOLOX). Returns (loss, {"box", "cls", "obj"})."""

    def __init__(self, nc: int, box_gain: float = 5.0, cls_gain: float = 1.0, obj_gain: float = 1.0,
                 topk: int = 10):
        super().__init__()
        self.nc, self.topk = nc, topk
        self.box_gain, self.cls_gain, self.obj_gain = box_gain, cls_gain, obj_gain

    def forward(self, det, targets: torch.Tensor, size: int):
        logits, boxes, obj = flatten_det(det)                                 # (B, A, nc), (B, A, 4), (B, A)
        points, _ = make_anchors(det)
        logits, obj = logits.float(), obj.float()
        scores = det_scores(logits.detach(), obj.detach())
        tgt = targets_to_xyxy(targets.to(logits.device).float(), size)
        fgs, tboxes, tscores = [], [], []
        for i in range(len(logits)):
            t = tgt[tgt[:, 0] == i]
            fg, tb, ts = task_aligned_assign(scores[i], boxes[i].detach(), points, t[:, 1].long(), t[:, 2:6],
                                             self.topk)
            fgs.append(fg), tboxes.append(tb), tscores.append(ts)
        fg, tbox, tscore = torch.stack(fgs), torch.stack(tboxes), torch.stack(tscores)
        n_pos = fg.sum().clamp(min=1).float()

        cls = focal_loss(logits, (tscore > 0).float()) / n_pos        # which species: hard 0/1 targets
        obj_l = quality_focal_loss(obj, tscore.amax(-1)) / n_pos      # how good the box is: IoU-aware quality
        if fg.any():
            box = (1.0 - ciou(boxes[fg], tbox[fg])).sum() / n_pos
        else:
            box = boxes.sum() * 0.0
        loss = self.box_gain * box + self.cls_gain * cls + self.obj_gain * obj_l
        return loss, {"box": box.detach(), "cls": cls.detach(), "obj": obj_l.detach()}


# ---------------------------------------------------------------- enhancement
def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    g = torch.exp(-(torch.arange(size, device=device, dtype=torch.float32) - size // 2) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()


def ssim_torch(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Mean SSIM of two (B, 3, H, W) batches, Gaussian 11x11 window (Wang et al., 2004). Differentiable."""
    x, y = x.float(), y.float()
    win = _gaussian_window(device=x.device)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_x, mu_y = F.conv2d(x, win, groups=3), F.conv2d(y, win, groups=3)
    sxx = F.conv2d(x * x, win, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, win, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, win, groups=3) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.mean()


class EnhancementLoss(nn.Module):
    """w_l1 * L1 + w_ssim * (1 - SSIM) + w_vgg * VGG19 feature distance, images in [0, 1]."""

    def __init__(self, w_l1: float = 1.0, w_ssim: float = 0.5, w_vgg: float = 0.05, vgg: bool = True):
        super().__init__()
        self.w = (w_l1, w_ssim, w_vgg)
        self.vgg = None
        if vgg and w_vgg > 0:
            from hydrolens_ml.models.enhancement.funie_gan import VGG19Content
            self.vgg = VGG19Content()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        pred, target = pred.float(), target.float()
        l1 = F.l1_loss(pred, target)
        ssim = 1.0 - ssim_torch(pred, target)
        vgg = self.vgg(pred * 2 - 1, target * 2 - 1) if self.vgg is not None else pred.new_zeros(())
        loss = self.w[0] * l1 + self.w[1] * ssim + self.w[2] * vgg
        return loss, {"l1": l1.detach(), "ssim": ssim.detach(), "vgg": vgg.detach()}


class UncertaintyWeighting(nn.Module):
    """total = sum_i exp(-s_i) * L_i + s_i with learned s_i = log(sigma_i^2) (Kendall et al., 2018)."""

    def __init__(self, n: int = 2):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n))

    def forward(self, losses):
        return sum(torch.exp(-s) * l + s for s, l in zip(self.log_vars, losses))

    def weights(self) -> list[float]:
        return torch.exp(-self.log_vars.detach()).tolist()


class GradNorm(nn.Module):
    """GradNorm task weighting (Chen et al., ICML 2018): keeps either task from taking over the shared backbone.

    Each task i has a weight w_i (sum fixed to the number of tasks). On a shared layer W it compares the size of
    the weighted gradients G_i = w_i * ||dL_i/dW|| with a target  mean(G) * r_i^alpha, where r_i is how slowly task
    i is learning (L_i(t) / L_i(0), relative to the mean). A task whose gradient is too large (it would overwrite
    the shared features) gets a smaller weight; a task that lags behind gets a larger one.

    G_i is linear in w_i, so d|G_i - target_i| / dw_i = sign(G_i - target_i) * ||dL_i/dW||: the weights are updated
    in closed form from the two plain gradient norms, with no second-order backward pass through the network.
    The model is trained on  sum_i w_i * L_i  with the weights held fixed (forward()).

    Two safeguards for this network (both found on the first Kaggle run, 2026-12-11, where w_det fell to 0.34 in one
    epoch and kept falling):
      * start: the enhancement decoder starts as the identity (output = input), so its loss at step 0 is already low
        and any early rise looked like "enhancement is learning slowly". The weights stay at 1 for the first `start`
        updates (the LR warm-up), and L_i(0) is the running mean of the losses at that point, not one noisy first step.
      * bounds: each weight stays in [w_min, n - (n - 1) * w_min] (0.5-1.5 for two tasks), so GradNorm can rebalance
        the tasks but never switch one of them almost off.
    """

    def __init__(self, n: int = 2, alpha: float = 1.5, lr: float = 0.025, start: int = 0, w_min: float = 0.5):
        super().__init__()
        self.alpha, self.lr, self.n, self.start = alpha, lr, n, start
        self.w_min, self.w_max = w_min, n - (n - 1) * w_min
        self.register_buffer("w", torch.ones(n))
        self.register_buffer("l0", torch.zeros(n))          # reference losses (set when the weighting starts)
        self.register_buffer("loss_avg", torch.zeros(n))    # running mean of the losses (for l0)
        self.register_buffer("adam_m", torch.zeros(n))
        self.register_buffer("adam_v", torch.zeros(n))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))   # weight updates made
        self.register_buffer("seen", torch.zeros((), dtype=torch.long))    # calls to update()

    def forward(self, losses):
        w = self.w.clone()   # a snapshot: update() later changes self.w in place before the backward pass
        return sum(wi * l for wi, l in zip(w, losses))

    def weights(self) -> list[float]:
        return self.w.tolist()

    def _bound(self) -> None:
        for _ in range(5):   # clamp and renormalise until both hold (exact for two tasks after one round)
            self.w.clamp_(self.w_min, self.w_max)
            self.w.mul_(self.n / self.w.sum())

    @torch.no_grad()
    def update(self, losses, grad_norms) -> None:
        """losses: current task losses (floats or 0-d tensors); grad_norms: ||dL_i/dW|| on the shared layer."""
        loss = torch.as_tensor([float(x) for x in losses], device=self.w.device)
        g = torch.as_tensor([float(x) for x in grad_norms], device=self.w.device)
        if not (torch.isfinite(loss).all() and torch.isfinite(g).all()) or (g <= 0).any() or (loss <= 0).any():
            return                                         # AMP overflow or a task without loss this step
        self.seen += 1
        k = min(int(self.seen), 50)                        # running mean over the last ~50 updates
        self.loss_avg.mul_(1 - 1 / k).add_(loss / k)
        if self.seen <= self.start:                        # warm-up: weights stay at 1
            if self.seen == self.start:
                self.l0.copy_(self.loss_avg)               # reference = mean loss at the end of the warm-up
            return
        if self.steps == 0 and self.start == 0:
            self.l0.copy_(loss)
        ratio = loss / self.l0
        r = ratio / ratio.mean()                           # > 1: this task is learning more slowly than average
        G = self.w * g
        target = G.mean() * r ** self.alpha                # a constant, as in the paper
        grad_w = torch.sign(G - target) * g
        self.steps += 1                                    # Adam on the weights (the paper's optimiser)
        b1, b2, t = 0.9, 0.999, self.steps.item()
        self.adam_m.mul_(b1).add_(grad_w, alpha=1 - b1)
        self.adam_v.mul_(b2).addcmul_(grad_w, grad_w, value=1 - b2)
        step = self.lr * (self.adam_m / (1 - b1 ** t)) / ((self.adam_v / (1 - b2 ** t)).sqrt() + 1e-8)
        self.w.sub_(step)
        self._bound()                                      # sum of weights = number of tasks, each within bounds


def task_grad_stats(losses, groups: dict, scale: float = 1.0) -> dict:
    """Per-task gradients on shared parameter groups, without touching .grad.

    losses: [L_det, L_enh] still attached to the graph (retain_graph is used, so the training backward works
    afterwards). groups: name -> list of shared parameters. Returns, per group, the cosine similarity between
    the two task gradients (negative = the tasks pull the shared weights in opposite directions, i.e. one
    "cannibalises" the other) and each task's gradient norm. `scale` undoes an AMP loss scale.
    """
    params = [p for ps in groups.values() for p in ps]
    grads = []
    for l in losses:
        g = torch.autograd.grad(l, params, retain_graph=True, allow_unused=True)
        grads.append([torch.zeros_like(p) if gi is None else gi.float() / scale for p, gi in zip(params, g)])
    out, i = {}, 0
    for name, ps in groups.items():
        a = torch.cat([x.flatten() for x in grads[0][i:i + len(ps)]])
        b = torch.cat([x.flatten() for x in grads[1][i:i + len(ps)]])
        i += len(ps)
        na, nb = a.norm(), b.norm()
        out[name] = {"cos": float((a @ b) / (na * nb + 1e-12)), "norm_det": float(na), "norm_enh": float(nb)}
    return out
