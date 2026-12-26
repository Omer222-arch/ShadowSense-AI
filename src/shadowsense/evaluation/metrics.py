"""Pixel-aggregated semantic segmentation metrics excluding ignore/nodata (§2.6, §9)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from shadowsense.data.loader import CLEAR, IGNORE, SHADOW, THICK_CLOUD, THIN_CLOUD

CLASS_NAMES: dict[int, str] = {
    CLEAR: "clear",
    THICK_CLOUD: "thick_cloud",
    THIN_CLOUD: "thin_cloud",
    SHADOW: "shadow",
}


def update_confusion(
    confusion: np.ndarray,
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = 4,
    ignore_index: int = IGNORE,
) -> np.ndarray:
    """Accumulate (num_classes, num_classes) confusion matrix ignoring ignore_index pixels."""
    p = np.asarray(pred).ravel()
    t = np.asarray(target).ravel()
    valid = (t != ignore_index) & (t >= 0) & (t < num_classes) & (p >= 0) & (p < num_classes)
    if not np.any(valid):
        return confusion
    p_v = p[valid].astype(np.int64)
    t_v = t[valid].astype(np.int64)
    idx = t_v * num_classes + p_v
    counts = np.bincount(idx, minlength=num_classes * num_classes)
    confusion += counts.reshape(num_classes, num_classes)
    return confusion


def compute_metrics_from_confusion(
    confusion: np.ndarray,
    water_shadow_fp: int = 0,
    water_valid_pixels: int = 0,
) -> dict[str, float | int | None]:
    """Compute shadow IoU, Dice, Precision, Recall, mIoU, and optional water FP rate."""
    num_classes = confusion.shape[0]
    total_valid = int(confusion.sum())

    tp_arr = np.diag(confusion).astype(np.float64)
    fp_arr = confusion.sum(axis=0).astype(np.float64) - tp_arr
    fn_arr = confusion.sum(axis=1).astype(np.float64) - tp_arr

    ious: list[float] = []
    for c in range(num_classes):
        denom = tp_arr[c] + fp_arr[c] + fn_arr[c]
        if denom > 0:
            ious.append(float(tp_arr[c] / denom))

    tp_s = float(tp_arr[SHADOW])
    fp_s = float(fp_arr[SHADOW])
    fn_s = float(fn_arr[SHADOW])

    s_denom_iou = tp_s + fp_s + fn_s
    s_denom_dice = 2.0 * tp_s + fp_s + fn_s
    s_denom_prec = tp_s + fp_s
    s_denom_rec = tp_s + fn_s

    shadow_iou = float(tp_s / s_denom_iou) if s_denom_iou > 0 else 0.0
    shadow_dice = float((2.0 * tp_s) / s_denom_dice) if s_denom_dice > 0 else 0.0
    shadow_precision = float(tp_s / s_denom_prec) if s_denom_prec > 0 else 0.0
    shadow_recall = float(tp_s / s_denom_rec) if s_denom_rec > 0 else 0.0
    miou = float(np.mean(ious)) if ious else 0.0
    accuracy = float(tp_arr.sum() / total_valid) if total_valid > 0 else 0.0
    water_fp_rate = (
        float(water_shadow_fp / water_valid_pixels) if water_valid_pixels > 0 else None
    )
    clear_water_retention = (
        float(1.0 - water_fp_rate) if water_fp_rate is not None else None
    )

    return {
        "shadow_iou": shadow_iou,
        "shadow_dice": shadow_dice,
        "shadow_precision": shadow_precision,
        "shadow_recall": shadow_recall,
        "miou": miou,
        "accuracy": accuracy,
        "valid_pixels": total_valid,
        "shadow_tp": int(tp_s),
        "shadow_fp": int(fp_s),
        "shadow_fn": int(fn_s),
        "water_fp_rate": water_fp_rate,
        "clear_water_retention": clear_water_retention,
        "water_valid_pixels": int(water_valid_pixels),
    }


@dataclass
class ConfusionAccumulator:
    """Tracks global and per-ROI confusion matrices across an evaluation split."""

    num_classes: int = 4
    ignore_index: int = IGNORE
    global_confusion: np.ndarray = field(init=False)
    roi_confusions: dict[str, np.ndarray] = field(default_factory=dict)
    water_shadow_fp: int = 0
    water_valid_pixels: int = 0
    roi_water_fp: dict[str, int] = field(default_factory=dict)
    roi_water_valid: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.global_confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        roi_id: str,
        water_mask: np.ndarray | None = None,
    ) -> None:
        update_confusion(
            self.global_confusion,
            pred,
            target,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        if roi_id not in self.roi_confusions:
            self.roi_confusions[roi_id] = np.zeros(
                (self.num_classes, self.num_classes), dtype=np.int64
            )
            self.roi_water_fp[roi_id] = 0
            self.roi_water_valid[roi_id] = 0

        update_confusion(
            self.roi_confusions[roi_id],
            pred,
            target,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )

        if water_mask is not None:
            valid_water = np.asarray(water_mask, dtype=bool) & (np.asarray(target) != self.ignore_index)
            w_count = int(np.sum(valid_water))
            w_fp = int(np.sum((np.asarray(pred) == SHADOW) & valid_water & (np.asarray(target) != SHADOW)))
            self.water_valid_pixels += w_count
            self.water_shadow_fp += w_fp
            self.roi_water_valid[roi_id] += w_count
            self.roi_water_fp[roi_id] += w_fp

    def compute(self) -> dict[str, float | int | None]:
        return compute_metrics_from_confusion(
            self.global_confusion,
            water_shadow_fp=self.water_shadow_fp,
            water_valid_pixels=self.water_valid_pixels,
        )
