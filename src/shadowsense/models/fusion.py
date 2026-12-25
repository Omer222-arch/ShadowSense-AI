"""Support-aware soft residual geometry fusion and model variants B1-B6 (§7.2, §7.3, Review §7)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from shadowsense.geometry.projection import DEFAULT_HEIGHTS_M, prior_batch, shuffle_cloud_map

MODEL_VARIANTS = frozenset({
    "B1_unet",
    "B2_ssl_unet",
    "B3_hard_geometry",
    "B4_soft_residual",
    "B5_zero_prior",
    "B5_support_only",
    "B6_wrong_azimuth",
    "B6_shuffled_cloud",
})


class ShadowFusion(nn.Module):
    """Zero-initialized, support-aware residual fusion adjusting only shadow logits (§7.2, Review p.7).

    Inputs concatenated along channels (8 total):
        baseline_logits (4) | prior (1) | support (1) | nir (1) | available (1)

    At initialization, self.delta[-1] has zero weights and bias so outputs match
    baseline logits identically. For any pixel where `available == 0` OR `support == 0`,
    `torch.where` returns exact `baseline_logits[:, 3:4]` regardless of training state
    or non-finite values in inactive branches.
    """

    def __init__(self) -> None:
        super().__init__()
        self.delta = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1),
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
        support: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # logits: (B, 4, H, W); prior, support, nir, available: (B, 1, H, W)
        if support is None:
            support = (available > 0.5).to(logits.dtype)

        active_mask = (available > 0.5) & (support > 0.0)
        # Sanitize inputs before conv so NaNs in inactive samples/pixels never taint gradients or outputs
        safe_logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
        safe_prior = torch.nan_to_num(prior, nan=0.0, posinf=1.0, neginf=0.0)
        safe_support = torch.nan_to_num(support, nan=0.0, posinf=1.0, neginf=0.0)
        safe_nir = torch.nan_to_num(nir, nan=0.0, posinf=0.0, neginf=0.0)
        safe_avail = torch.nan_to_num(available, nan=0.0, posinf=1.0, neginf=0.0)

        x = torch.cat([safe_logits, safe_prior, safe_support, safe_nir, safe_avail], dim=1)
        correction = self.delta(x)
        adjusted_shadow = torch.where(active_mask, logits[:, 3:4] + correction, logits[:, 3:4])
        return torch.cat([logits[:, :3], adjusted_shadow], dim=1)


class ShadowSenseModel(nn.Module):
    """Unified wrapper supporting spectral baselines (B1/B2), hard geometry (B3),
    support-aware soft residual fusion (B4), zero-prior/support-only controls (B5/B5_support_only),
    and wrong-azimuth/shuffled-cloud negative controls (B6/B6_shuffled_cloud).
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
        shuffle_seed: int = 42,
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
        self.shuffle_seed = int(shuffle_seed)

        uses_fusion = variant in {
            "B4_soft_residual",
            "B5_zero_prior",
            "B5_support_only",
            "B6_wrong_azimuth",
            "B6_shuffled_cloud",
        }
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
        precomputed_support: torch.Tensor | None = None,
        valid_masks: np.ndarray | None = None,
        precomputed_baseline_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run forward pass and return logits, baseline_logits, cloud_prob, prior, support, and available."""
        B, _, H, W = images.shape
        device = images.device

        if precomputed_baseline_logits is not None:
            baseline_logits = precomputed_baseline_logits.to(device=device)
        else:
            baseline_logits = self.backbone(images)
        cloud_prob = self.compute_cloud_prob(baseline_logits)

        if self.variant in {"B1_unet", "B2_ssl_unet"}:
            zero_t = torch.zeros((B, 1, H, W), device=device, dtype=baseline_logits.dtype)
            return {
                "logits": baseline_logits,
                "baseline_logits": baseline_logits,
                "cloud_prob": cloud_prob,
                "prior": zero_t,
                "support": zero_t,
                "available": zero_t,
            }

        if self.variant == "B5_zero_prior":
            # Equal-capacity control with both prior and spatial support zeroed out
            prior_t = torch.zeros((B, 1, H, W), device=device, dtype=baseline_logits.dtype)
            support_t = torch.ones((B, 1, H, W), device=device, dtype=baseline_logits.dtype)
            avail_t = torch.ones((B, 1, H, W), device=device, dtype=baseline_logits.dtype)
        elif precomputed_prior is not None and precomputed_available is not None:
            prior_t = precomputed_prior.to(device=device, dtype=baseline_logits.dtype)
            avail_t = precomputed_available.to(device=device, dtype=baseline_logits.dtype)
            support_t = (
                precomputed_support.to(device=device, dtype=baseline_logits.dtype)
                if precomputed_support is not None
                else (avail_t > 0.5).to(baseline_logits.dtype)
            )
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
            if self.variant == "B6_shuffled_cloud":
                cloud_np = np.stack(
                    [shuffle_cloud_map(cloud_np[i], seed=self.shuffle_seed + i) for i in range(B)],
                    axis=0,
                )

            prior_np, support_np, avail_np = prior_batch(
                cloud_np,
                az_degs=az_list,
                zen_degs=zen_list,
                pixel_m=self.pixel_m,
                heights_m=self.heights_m,
                combine=self.combine,
                valid_masks=valid_masks,
                return_support=True,
            )
            if self.variant == "B5_support_only":
                # Matched spatial support control: keep real per-pixel support, zero out cloud prior
                prior_np = np.zeros_like(prior_np)

            prior_t = torch.from_numpy(prior_np).to(device=device, dtype=baseline_logits.dtype)
            support_t = torch.from_numpy(support_np).to(device=device, dtype=baseline_logits.dtype)
            avail_t = torch.from_numpy(avail_np).to(device=device, dtype=baseline_logits.dtype)

        if self.variant == "B3_hard_geometry":
            # Hard geometric masking only where geometry is available and source support > 0
            active = (avail_t > 0.5) & (support_t > 0.0)
            candidate_mask = (prior_t > 0.1).to(baseline_logits.dtype)
            penalty = (1.0 - candidate_mask) * active.to(baseline_logits.dtype) * self.hard_mask_penalty
            shadow_logits = baseline_logits[:, 3:4] - penalty
            logits = torch.cat([baseline_logits[:, :3], shadow_logits], dim=1)
        else:
            assert self.fusion is not None
            nir = images[:, self.nir_band_idx : self.nir_band_idx + 1]
            logits = self.fusion(baseline_logits, prior_t, nir, avail_t, support=support_t)

        return {
            "logits": logits,
            "baseline_logits": baseline_logits,
            "cloud_prob": cloud_prob,
            "prior": prior_t,
            "support": support_t,
            "available": avail_t,
        }
