"""UniMamba: one network that enhances an underwater image AND detects marine species in it.

Why one network (A1): the two-stage baseline (FUnIE-GAN, then YOLOv8s on its output) drops URPC2020
mAP@0.5 from 78.7% to 42.7%, because the detector sees GAN-made colours and textures it never trained
on (progress.md, 2026-12-03). Here both tasks read the SAME backbone features of the RAW image:
  * the detection branch never looks at the enhanced image, so enhancement artefacts cannot hurt it;
  * the enhancement branch reuses features the detector learned, so it costs little extra.

Layout (input 3 x H x W in [0, 1], H and W multiples of 32):

  stride  backbone                                   used by
  1/2     ResNet-18 stem (ImageNet init), 64 ch      enhancement skip
  1/4     ResNet-18 layer1, 64 ch                    enhancement skip
  1/8     ResNet-18 layer2, 128 ch                   enhancement skip, detection P3
  1/16    conv down + 2 SS2D (Mamba-2) blocks, 192   enhancement skip, detection P4
  1/32    conv down + 2 SS2D (Mamba-2) blocks, 384   enhancement start, detection P5

  enhancement: U-Net style decoder back to full size, predicts a correction added to the input
  detection:   FPN + PAN neck (96 ch) -> anchor-free decoupled head (class, objectness, box distances)

Mamba is used only at 1/16 and 1/32: global context where the map is small. At 1/8 a scan is 4x
longer and the benchmark showed it nearly doubles the cost (mamba*_if_at_1/8 rows).

Depth 2 + 2 (not the 4 + 2 first planned): on the T4 the four 1/16 blocks alone took 15.8 of 28.7 ms.
With 2 + 2 blocks and torch.compile the whole model fits the 15.4 ms budget of PER-3 with room for NMS
(timings in progress.md, 2026-12-03). For deployment wrap the model with compile_for_inference().
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from hydrolens_ml.models.backbone.ss2d import SS2DBlock

STRIDES = (8, 16, 32)


class ConvBNAct(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1):
        super().__init__(nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False), nn.BatchNorm2d(c_out), nn.SiLU())


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(ConvBNAct(c, c), ConvBNAct(c, c))

    def forward(self, x):
        return x + self.body(x)


class ConvAct(nn.Sequential):
    """Conv + SiLU without normalisation: the enhancement decoder outputs absolute colours, and
    BatchNorm statistics differ between 256 px enhancement crops and 640 px detection images."""

    def __init__(self, c_in: int, c_out: int, k: int = 3):
        super().__init__(nn.Conv2d(c_in, c_out, k, 1, k // 2), nn.SiLU())


class ResNetStem(nn.Module):
    """The first three stages of torchvision's ResNet-18: features at 1/2, 1/4, 1/8 (64, 64, 128 ch).

    freeze_bn (off by default): the BatchNorm layers keep their ImageNet statistics and scales (eval mode, no
    gradient). Kept as an option only: a stress test showed that with frozen BatchNorm the convolutions scale the
    features up even faster when the enhancement decoder asks for it; the fix is the decoder's input GroupNorm."""

    def __init__(self, pretrained: bool, freeze_bn: bool = False):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.s2 = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.s4 = nn.Sequential(r.maxpool, r.layer1)
        self.s8 = r.layer2
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.freeze_bn = freeze_bn
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        e1 = self.s2((x - self.mean) / self.std)
        e2 = self.s4(e1)
        return e1, e2, self.s8(e2)


SCANS = ("cross4", "alt2")


def scan_orders(scan: str, i: int) -> tuple:
    """Scan orders of block i of a stage.
    cross4: VMamba's four orders in every block (rows, columns, both reversed).
    alt2:   two orders per block, alternating: even blocks rows forward + backward, odd blocks columns forward +
            backward. Half the scan work per block; each block still sees the whole map, and a stage of 2 blocks
            still uses both axes (as in Vision Mamba / LocalMamba-style designs)."""
    if scan == "cross4":
        return ("row", "col", "row_rev", "col_rev")
    if scan == "alt2":
        return ("row", "row_rev") if i % 2 == 0 else ("col", "col_rev")
    raise ValueError(f"scan must be one of {SCANS}, got {scan!r}")


class MambaStage(nn.Sequential):
    """Conv down + SS2D blocks. grad_checkpoint=True (training only) stores just each block's input and
    recomputes the block in the backward pass: the Mamba-2 chunk tensors are the largest activations of the
    network, so this trades ~20-30% more compute for much less GPU memory. Only the SS2D blocks are
    checkpointed: they use LayerNorm, so recomputing them changes nothing (a recomputed BatchNorm would
    update its running statistics twice)."""

    def __init__(self, c_in: int, c_out: int, depth: int, mamba: int, scan: str = "cross4",
                 d_state: int | None = None):
        super().__init__(ConvBNAct(c_in, c_out, 3, 2),
                         *[SS2DBlock(c_out, mamba=mamba, d_state=d_state, orders=scan_orders(scan, i))
                           for i in range(depth)])
        self.grad_checkpoint = False

    def forward(self, x):
        x = self[0](x)
        for block in list(self)[1:]:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


class Up(nn.Module):
    """Upsample x2, concatenate the skip (unless skips are switched off), fuse."""

    def __init__(self, c_in: int, c_skip: int, c_out: int, skip: bool = True):
        super().__init__()
        self.skip = skip
        self.fuse = nn.Sequential(ConvAct(c_in + (c_skip if skip else 0), c_out, 1), ConvAct(c_out, c_out))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], 1) if self.skip else x)


class EnhancementDecoder(nn.Module):
    """skips=False is the BO-10(c) ablation: the decoder upsamples from 1/32 alone, without the encoder
    features of the finer levels (the residual connection to the input image, FE-3a.2, stays)."""

    def __init__(self, ch=(64, 64, 128, 192, 384), skips: bool = True, norm: bool = True):
        super().__init__()
        e1, e2, p3, p4, p5 = ch
        # GroupNorm on every backbone feature the decoder reads (not on the input image, which carries the true
        # colours). Without it the decoder is rewarded for larger shared features: in Kaggle run 5 the enhancement
        # loss scaled the ResNet layer1 features up 13x (BatchNorm scales 2.8 -> 41) until FP16 overflowed and
        # training froze. GroupNorm makes the decoder blind to the scale of its inputs, so that pressure is gone,
        # and it has no running statistics (no train/eval gap between 256 px crops and 640 px images).
        self.norms = nn.ModuleList(nn.GroupNorm(8, c) if norm else nn.Identity() for c in ch)
        self.u4, self.u3 = Up(p5, p4, 128, skips), Up(128, p3, 96, skips)
        self.u2, self.u1 = Up(96, e2, 64, skips), Up(64, e1, 32, skips)
        self.u0 = Up(32, 3, 16, skips)
        self.out = nn.Conv2d(16, 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight)  # starts as the identity: enhanced = input
        nn.init.zeros_(self.out.bias)

    def forward(self, img, e1, e2, p3, p4, p5):
        if self.training and torch.is_autocast_enabled(img.device.type):
            # FP32 while training: this decoder has no normalisation, so its activations are unbounded and
            # overflowed FP16 in Kaggle run 4 (epoch 5). Inference keeps the autocast dtype.
            with torch.autocast(img.device.type, enabled=False):
                return self._forward(*(t.float() for t in (img, e1, e2, p3, p4, p5)))
        return self._forward(img, e1, e2, p3, p4, p5)

    def _forward(self, img, e1, e2, p3, p4, p5):
        e1, e2, p3, p4, p5 = (n(f) for n, f in zip(self.norms, (e1, e2, p3, p4, p5)))
        d = self.u0(self.u1(self.u2(self.u3(self.u4(p5, p4), p3), e2), e1), img)
        out = img + self.out(d)
        if self.training:
            # straight-through clamp: the forward value is clamped as at inference, but the gradient passes.
            # A plain clamp gives zero gradient to any pixel outside [0, 1], so the loss could never pull it
            # back; PSNR fell every epoch (15.8 -> 9.2 dB) until the decoder overflowed.
            return out + (out.clamp(0, 1) - out).detach()
        return out.clamp(0, 1)


class PAN(nn.Module):
    """FPN (top-down) + PAN (bottom-up) over P3, P4, P5, all at c channels."""

    def __init__(self, ch=(128, 192, 384), c: int = 96):
        super().__init__()
        self.lat = nn.ModuleList(ConvBNAct(ci, c, 1) for ci in ch)
        self.td4, self.td3 = ResBlock(c), ResBlock(c)
        self.down3, self.down4 = ConvBNAct(c, c, 3, 2), ConvBNAct(c, c, 3, 2)
        self.bu4, self.bu5 = ResBlock(c), ResBlock(c)

    def forward(self, p3, p4, p5):
        l3, l4, l5 = (m(p) for m, p in zip(self.lat, (p3, p4, p5)))
        t4 = self.td4(l4 + F.interpolate(l5, size=l4.shape[-2:], mode="nearest"))
        t3 = self.td3(l3 + F.interpolate(t4, size=l3.shape[-2:], mode="nearest"))
        b4 = self.bu4(t4 + self.down3(t3))
        b5 = self.bu5(l5 + self.down4(b4))
        return t3, b4, b5


class DetectHead(nn.Module):
    """Anchor-free decoupled head shared by the three levels (FE-3b.2: boxes, objectness, species).

    Per location (as in YOLOX, Ge et al., 2021):
      * class branch: species logits (nc)                       -> trained with focal loss
      * box branch:   4 distances (left, top, right, bottom) from the cell centre to the box sides, in
                      strides, and 1 objectness logit ("is there a well-placed box here")
                                                                -> CIoU loss / quality focal loss
    A detection's confidence is sigmoid(class) * sigmoid(objectness).
    """

    def __init__(self, nc: int, c: int = 96):
        super().__init__()
        self.nc = nc
        self.cls = nn.Sequential(ConvBNAct(c, c), ConvBNAct(c, c), nn.Conv2d(c, nc, 1))
        self.reg_stem = nn.Sequential(ConvBNAct(c, c), ConvBNAct(c, c))
        self.box, self.obj = nn.Conv2d(c, 4, 1), nn.Conv2d(c, 1, 1)
        self.scales = nn.Parameter(torch.ones(len(STRIDES)))
        prior = -math.log((1 - 0.01) / 0.01)                                  # start at p = 0.01
        nn.init.constant_(self.cls[-1].bias, prior)
        nn.init.constant_(self.obj.bias, prior)
        nn.init.constant_(self.box.bias, math.log(math.e ** 2 - 1))           # softplus -> 2 strides

    def forward(self, feats):
        out = []
        for f, s in zip(feats, self.scales):
            r = self.reg_stem(f)
            out.append((self.cls(f), F.softplus(self.box(r)) * s, self.obj(r)))
        return out


class UniMamba(nn.Module):
    """forward(x) -> {"enhanced": B x 3 x H x W in [0, 1], "det": [(cls_logits, ltrb, obj_logit) per stride 8/16/32]}.

    tasks selects what to compute: ("enhance", "detect") at deployment; one of them for single-task
    training batches (an enhancement batch has no boxes, a URPC batch has no clean reference).
    """

    def __init__(self, nc: int = 4, pretrained: bool = True, mamba: int = 2, depths=(2, 2), neck: int = 96,
                 skips: bool = True, scan: str = "cross4", d_state: int | None = None,
                 freeze_stem_bn: bool = False, decoder_norm: bool = False):
        super().__init__()
        self.nc = nc
        self.stem = ResNetStem(pretrained, freeze_stem_bn)
        self.stage4 = MambaStage(128, 192, depths[0], mamba, scan, d_state)
        self.stage5 = MambaStage(192, 384, depths[1], mamba, scan, d_state)
        self.decoder = EnhancementDecoder(skips=skips, norm=decoder_norm)
        self.neck = PAN(c=neck)
        self.head = DetectHead(nc, neck)

    def set_grad_checkpointing(self, on: bool = True) -> None:
        """VRAM saving for training (see MambaStage). No effect in eval mode or under no_grad."""
        self.stage4.grad_checkpoint = self.stage5.grad_checkpoint = on

    def shared_groups(self) -> dict:
        """The backbone parameters both tasks train, by stage (for gradient-conflict measurements)."""
        return {"stem": [p for p in self.stem.parameters() if p.requires_grad],
                "stage4": list(self.stage4.parameters()), "stage5": list(self.stage5.parameters())}

    def gradnorm_layer(self) -> list:
        """GradNorm's 'last shared layer': the last SS2D block of the deepest stage, which both branches read."""
        return list(self.stage5[-1].parameters())

    def forward(self, x: torch.Tensor, tasks=("enhance", "detect")) -> dict:
        e1, e2, p3 = self.stem(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        out = {}
        if "enhance" in tasks:
            out["enhanced"] = self.decoder(x, e1, e2, p3, p4, p5)
        if "detect" in tasks:
            out["det"] = self.head(self.neck(p3, p4, p5))
        return out


def compile_for_inference(model: nn.Module, mode: str = "reduce-overhead") -> nn.Module:
    """torch.compile for a fixed-size input on a GPU: fuses the many small Mamba-2 element-wise ops into a
    few kernels and ("reduce-overhead") replays them as one CUDA graph. Halved UniMamba's time on the T4
    (28.7 -> 15.4 ms at depth 4 + 2). Still plain PyTorch, no custom kernels. The first calls are slow
    (compilation, ~1-3 min); on CPU or if compilation fails, the model is returned unchanged."""
    if not torch.cuda.is_available():
        return model
    try:
        return torch.compile(model, mode=mode)
    except Exception as e:  # noqa: BLE001
        print(f"torch.compile unavailable ({type(e).__name__}): running uncompiled")
        return model


# ---------------------------------------------------------------- boxes
def make_anchors(det, strides=STRIDES):
    """Cell centres in pixels (A, 2) and the stride of each (A,), in the order flatten_det uses."""
    pts, st = [], []
    for (cls, *_), s in zip(det, strides):
        h, w = cls.shape[-2:]
        ys, xs = torch.meshgrid(torch.arange(h, device=cls.device), torch.arange(w, device=cls.device),
                                indexing="ij")
        pts.append((torch.stack([xs, ys], -1).reshape(-1, 2).float() + 0.5) * s)
        st.append(torch.full((h * w,), float(s), device=cls.device))
    return torch.cat(pts), torch.cat(st)


def flatten_det(det, strides=STRIDES):
    """-> class logits (B, A, nc), boxes (B, A, 4) as x1 y1 x2 y2 in pixels, objectness logits (B, A)."""
    pts, st = make_anchors(det, strides)
    logits = torch.cat([c.flatten(2) for c, _, _ in det], 2).transpose(1, 2)
    ltrb = torch.cat([r.flatten(2) for _, r, _ in det], 2).transpose(1, 2).float() * st[None, :, None]
    obj = torch.cat([o.flatten(1) for _, _, o in det], 1)
    boxes = torch.cat([pts - ltrb[..., :2], pts + ltrb[..., 2:]], -1)
    return logits, boxes, obj


def det_scores(logits: torch.Tensor, obj: torch.Tensor) -> torch.Tensor:
    """Confidence per class = sigmoid(class) * sigmoid(objectness), (B, A, nc)."""
    return logits.float().sigmoid() * obj.float().sigmoid().unsqueeze(-1)


@torch.no_grad()
def postprocess(det, conf: float = 0.25, iou: float = 0.6, max_det: int = 300):
    """Per image: (n, 6) tensor [x1, y1, x2, y2, score, class], after class-wise NMS."""
    from torchvision.ops import batched_nms

    logits, boxes, obj = flatten_det(det)
    scores = det_scores(logits, obj)
    out = []
    for s, b in zip(scores, boxes):
        idx, cls = (s > conf).nonzero(as_tuple=True)
        sc, bx = s[idx, cls], b[idx]
        if len(sc) > 30000:
            top = sc.topk(30000).indices
            sc, bx, cls = sc[top], bx[top], cls[top]
        keep = batched_nms(bx, sc, cls, iou)[:max_det]
        out.append(torch.cat([bx[keep], sc[keep, None], cls[keep, None].float()], 1))
    return out
