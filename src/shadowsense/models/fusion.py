"""Soft residual geometry fusion and unified model variants B1-B6 (§7.2, §7.3)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from shadowsense.geometry.projection import DEFAULT_HEIGHTS_M, prior_batch

MODEL_VARIANTS = frozenset({
    "B1_unet",
    "B2_ssl_unet",
    "B3_hard_geometry",
    "B4_soft_residual",
    "B5_zero_prior",
    "B6_wrong_azimuth",
})


class ShadowFusion(nn.Module):
    """Zero-initialized residual fusion adjusting only shadow logits (§7.2).

    At initialization, self.delta[-1] has zero weights and bias so outputs match
    baseline logits identically. When available == 0, outputs match baseline logits
    regardless of training state.
    """

    def __init__(self) -> None:
        super().__init__()
        self.delta = nn.Sequential(
            nn.Conv2d(7, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(
        self,
        logits: torch.Tensor,
        prior: torch.Tensor,
        nir: torch.Tensor,
        available: torch.Tensor,
    ) -> torch.Tensor:
        # logits: (B, 4, H, W); prior, nir, available: (B, 1, H, W)
        x = torch.cat([logits, prior, nir, available], dim=1)
        correction = self.delta(x) * available
        return torch.cat([logits[:, :3], logits[:, 3:4] + correction], dim=1)


class ShadowSenseModel(nn.Module):
    """Unified wrapper supporting spectral baseline (B1/B2), hard geometry (B3),
    proposed soft residual fusion (B4), zero-prior control (B5), and wrong-azimuth control (B6).
    """

    def __init__(
        self,
        backbone: nn.Module,
        variant: str = "B4_soft_residual",
        pixel_m: float = 10.0,
        heights_m: Sequence[float] = DEFAULT_HEIGHTS_M,
        combine: str = "max",
        nir_band_idx: int = 3,
        freeze_backbone: bool = False,
        hard_mask_penalty: float = 1e4,
        wrong_azimuth_offset_deg: float = 180.0,
    ) -> None:
        super().__init__()
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(MODEL_VARIANTS)}")

        self.backbone = backbone
        self.variant = variant
        self.pixel_m = float(pixel_m)
        self.heights_m = tuple(float(h) for h in heights_m)
        self.combine = combine
        self.nir_band_idx = int(nir_band_idx)
        self.hard_mask_penalty = float(hard_mask_penalty)
        self.wrong_azimuth_offset_deg = float(wrong_azimuth_offset_deg)

        uses_fusion = variant in {"B4_soft_residual", "B5_zero_prior", "B6_wrong_azimuth"}
        self.fusion = ShadowFusion() if uses_fusion else None

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def compute_cloud_prob(self, logits: torch.Tensor) -> torch.Tensor:
        """Compute predicted cloud probability P(thick_cloud) + P(thin_cloud) from logits."""
        probs = torch.softmax(logits, dim=1)
        return probs[:, 1] + probs[:, 2]

    def forward(
        self,
        images: torch.Tensor,
        sun_azimuth: Sequence[float | None] | None = None,
        sun_zenith: Sequence[float | None] | None = None,
        precomputed_prior: torch.Tensor | None = None,
        precomputed_available: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run forward pass and return logits, baseline_logits, cloud_prob, prior, and available."""
        B, _, H, W = images.shape
        device = images.device

        baseline_logits = self.backbone(images)
        cloud_prob = self.compute_cloud_prob(baseline_logits)

        if self.variant in {"B1_unet", "B2_ssl_unet"}:
            zero_prior = torch.zeros((B, 1, H, W), device=device, dtype=baseline_logits.dtype)
            zero_avail = torch.zeros((B, 1, H, W), device=device, dtype=baseline_logits.dtype)
            return {
                "logits": baseline_logits,
                "baseline_logits": baseline_logits,
                "cloud_prob": cloud_prob,
                "prior": zero_prior,
                "available": zero_avail,
            }

        if self.variant == "B5_zero_prior":
            prior_t = torch.zeros((B, 1, H, W), device=device, dtype=baseline_logits.dtype)
            avail_t = torch.ones((B, 1, H, W), device=device, dtype=baseline_logits.dtype)
        elif precomputed_prior is not None and precomputed_available is not None:
            prior_t = precomputed_prior.to(device=device, dtype=baseline_logits.dtype)
            avail_t = precomputed_available.to(device=device, dtype=baseline_logits.dtype)
        else:
            az_list: list[float | None] = (
                list(sun_azimuth) if sun_azimuth is not None else [None] * B
            )
            zen_list: list[float | None] = (
                list(sun_zenith) if sun_zenith is not None else [None] * B
            )
            if self.variant == "B6_wrong_azimuth":
                az_list = [
                    (float(a) + self.wrong_azimuth_offset_deg) % 360.0 if a is not None else None
                    for a in az_list
                ]
            cloud_np = cloud_prob.detach().cpu().numpy()
            prior_np, avail_np = prior_batch(
                cloud_np,
                az_degs=az_list,
                zen_degs=zen_list,
                pixel_m=self.pixel_m,
                heights_m=self.heights_m,
                combine=self.combine,
            )
            prior_t = torch.from_numpy(prior_np).to(device=device, dtype=baseline_logits.dtype)
            avail_t = torch.from_numpy(avail_np).to(device=device, dtype=baseline_logits.dtype)

        if self.variant == "B3_hard_geometry":
            # Hard geometric masking: suppress shadow logits outside candidate prior region (> 0.1)
            # only when geometry is available; otherwise keep baseline logits.
            candidate_mask = (prior_t > 0.1).to(baseline_logits.dtype)
            penalty = (1.0 - candidate_mask) * avail_t * self.hard_mask_penalty
            shadow_logits = baseline_logits[:, 3:4] - penalty
            logits = torch.cat([baseline_logits[:, :3], shadow_logits], dim=1)
        else:
            assert self.fusion is not None
            nir = images[:, self.nir_band_idx : self.nir_band_idx + 1]
            logits = self.fusion(baseline_logits, prior_t, nir, avail_t)

        return {
            "logits": logits,
            "baseline_logits": baseline_logits,
            "cloud_prob": cloud_prob,
            "prior": prior_t,
            "available": avail_t,
        }
