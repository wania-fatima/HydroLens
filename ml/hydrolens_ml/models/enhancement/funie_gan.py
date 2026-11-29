"""FUnIE-GAN baseline for underwater image enhancement.

Islam, Xia & Sattar, "Fast Underwater Image Enhancement for Improved Visual Perception",
IEEE RA-L 2020. Architecture follows the authors' PyTorch release:
  generator     = 5-level U-Net (32-128-256-256-256), tanh output in [-1, 1]
  discriminator = PatchGAN on (input, output) pairs, 16x16 patches for 256x256 images
  loss          = LSGAN + 7 * L1 + 3 * VGG19 content loss
The generator is fully convolutional: any H, W divisible by 32 works at inference.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Down(nn.Module):
    def __init__(self, cin: int, cout: int, bn: bool = True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=False)]
        if bn:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class _Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        return torch.cat([self.block(x), skip], dim=1)


class FUnIEGenerator(nn.Module):
    """Input/output: B x 3 x H x W in [-1, 1] (H, W divisible by 32)."""

    def __init__(self):
        super().__init__()
        self.down1 = _Down(3, 32, bn=False)
        self.down2 = _Down(32, 128)
        self.down3 = _Down(128, 256)
        self.down4 = _Down(256, 256)
        self.down5 = _Down(256, 256, bn=False)
        self.up1 = _Up(256, 256)
        self.up2 = _Up(512, 256)
        self.up3 = _Up(512, 128)
        self.up4 = _Up(256, 32)
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(64, 3, 4, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        u = self.up1(d5, d4)
        u = self.up2(u, d3)
        u = self.up3(u, d2)
        u = self.up4(u, d1)
        return self.final(u)


class FUnIEDiscriminator(nn.Module):
    """PatchGAN on the channel-concatenated (degraded, candidate) pair."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            _Down(6, 32, bn=False),
            _Down(32, 64),
            _Down(64, 128),
            _Down(128, 256),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(256, 1, 4, padding=1, bias=False),
        )

    def forward(self, degraded, candidate):
        return self.model(torch.cat([degraded, candidate], dim=1))


class VGG19Content(nn.Module):
    """L2 distance between VGG19 relu5_4 features (frozen, ImageNet weights).

    Expects images in [-1, 1]; converts to ImageNet normalisation internally.
    """

    def __init__(self):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:36].eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):  # keep frozen VGG in eval mode
        return super().train(False)

    def forward(self, a, b):
        a = ((a + 1) / 2 - self.mean) / self.std
        b = ((b + 1) / 2 - self.mean) / self.std
        return F.mse_loss(self.features(a), self.features(b))


def init_weights(m: nn.Module) -> None:
    """DCGAN-style init used by the FUnIE-GAN release."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
