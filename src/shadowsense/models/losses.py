"""Masked segmentation loss and train-only class weight estimation (§7.2, §9)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shadowsense.data.loader import IGNORE


def compute_class_weights(
    targets: Sequence[np.ndarray],
    num_classes: int = 4,
    ignore_index: int = IGNORE,
    max_weight: float = 10.0,
) -> torch.Tensor:
    """Estimate inverse-frequency class weights from TRAINING targets only."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for t in targets:
        arr = np.asarray(t)
        valid = arr[arr != ignore_index]
        for c in range(num_classes):
            counts[c] += np.sum(valid == c)

    total = counts.sum()
    if total == 0:
        return torch.ones(num_classes, dtype=torch.float32)

    weights = np.ones(num_classes, dtype=np.float64)
    for c in range(num_classes):
        if counts[c] > 0:
            weights[c] = total / (num_classes * counts[c])
        else:
            weights[c] = 1.0
    weights = np.clip(weights, 0.1, max_weight)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class MaskedSegmentationLoss(nn.Module):
    """Cross-entropy (with ignore_index=255) plus optional soft Dice loss over valid pixels."""

    def __init__(
        self,
        ignore_index: int = IGNORE,
        class_weights: torch.Tensor | None = None,
        dice_weight: float = 0.0,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.dice_weight = float(dice_weight)
        self.num_classes = int(num_classes)
        self.register_buffer(
            "class_weights",
            class_weights.float() if class_weights is not None else None,
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W), target: (B, H, W)
        weight = self.class_weights
        if weight is not None and weight.device != logits.device:
            weight = weight.to(logits.device)

        ce = F.cross_entropy(
            logits,
            target.long(),
            weight=weight,
            ignore_index=self.ignore_index,
        )

        if self.dice_weight <= 0.0:
            return ce

        valid_mask = target != self.ignore_index
        if not torch.any(valid_mask):
            return ce

        probs = torch.softmax(logits, dim=1)
        safe_target = torch.where(valid_mask, target.long(), torch.zeros_like(target.long()))
        one_hot = F.one_hot(safe_target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        mask_f = valid_mask.unsqueeze(1).float()

        probs_m = probs * mask_f
        target_m = one_hot * mask_f

        inter = (probs_m * target_m).sum(dim=(0, 2, 3))
        denom = probs_m.sum(dim=(0, 2, 3)) + target_m.sum(dim=(0, 2, 3))
        valid_classes = target_m.sum(dim=(0, 2, 3)) > 0
        if not torch.any(valid_classes):
            return ce
        dice_per_class = (2.0 * inter[valid_classes] + 1e-6) / (denom[valid_classes] + 1e-6)
        dice_loss = 1.0 - dice_per_class.mean()
        return ce + self.dice_weight * dice_loss
