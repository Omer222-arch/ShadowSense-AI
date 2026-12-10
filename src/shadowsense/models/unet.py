"""U-Net segmentation backbones supporting 6 Sentinel-2 bands and arbitrary patch sizes."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    """Double 3x3 convolution block with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ResBlock(nn.Module):
    """Standard 2-layer residual block for ResNet-18 U-Net encoder."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


def _pad_to_multiple(x: torch.Tensor, multiple: int = 16) -> tuple[torch.Tensor, int, int]:
    """Pad (B, C, H, W) tensor on bottom/right so H, W are divisible by `multiple`."""
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, h, w
    return F.pad(x, (0, pad_w, 0, pad_h), mode="reflect"), h, w


class UNet(nn.Module):
    """Compact 4-stage U-Net for 6-band Sentinel-2 semantic segmentation (4 classes)."""

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 4,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = _ConvBlock(in_channels, c1)
        self.enc2 = _ConvBlock(c1, c2)
        self.enc3 = _ConvBlock(c2, c3)
        self.bottleneck = _ConvBlock(c3, c4)
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = _ConvBlock(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(c1 * 2, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward_encoder(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        return e1, e2, e3, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad, orig_h, orig_w = _pad_to_multiple(x, multiple=8)
        e1, e2, e3, b = self.forward_encoder(x_pad)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        logits = self.head(d1)
        return logits[:, :, :orig_h, :orig_w]


class ResNet18UNet(nn.Module):
    """U-Net with a ResNet-18 style encoder for 6-band Sentinel-2 imagery (offline-safe)."""

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 4,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(_ResBlock(c1, c1, stride=1), _ResBlock(c1, c1, stride=1))
        self.layer2 = nn.Sequential(_ResBlock(c1, c2, stride=2), _ResBlock(c2, c2, stride=1))
        self.layer3 = nn.Sequential(_ResBlock(c2, c3, stride=2), _ResBlock(c3, c3, stride=1))
        self.layer4 = nn.Sequential(_ResBlock(c3, c4, stride=2), _ResBlock(c4, c4, stride=1))

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = _ConvBlock(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(c1 * 2, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward_encoder(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        s1 = self.layer1(self.stem(x))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        return s1, s2, s3, s4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad, orig_h, orig_w = _pad_to_multiple(x, multiple=8)
        s1, s2, s3, s4 = self.forward_encoder(x_pad)

        d3 = self.dec3(torch.cat([self.up3(s4), s3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))
        logits = self.head(d1)
        return logits[:, :, :orig_h, :orig_w]


def build_backbone(
    name: str = "unet",
    in_channels: int = 6,
    num_classes: int = 4,
    base_channels: int = 32,
) -> nn.Module:
    """Factory for supported ShadowSense segmentation backbones."""
    key = name.lower().strip()
    if key in {"unet", "custom"}:
        return UNet(in_channels=in_channels, num_classes=num_classes, base_channels=base_channels)
    if key in {"resnet18", "resnet18_unet"}:
        return ResNet18UNet(in_channels=in_channels, num_classes=num_classes, base_channels=base_channels)
    raise ValueError(f"Unknown backbone {name!r}; expected 'unet' or 'resnet18'.")
