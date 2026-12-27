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
) -> tuple[np.ndarray, int]:
    """Accumulate (num_classes, num_classes) confusion matrix ignoring ignore_index pixels.

    Returns (confusion, invalid_prediction_count) where invalid_prediction_count counts
    reference pixels (t != ignore_index) whose predicted code falls outside [0, num_classes).
    """
    p = np.asarray(pred).ravel()
    t = np.asarray(target).ravel()
    ref_valid = (t != ignore_index) & (t >= 0) & (t < num_classes)
    if not np.any(ref_valid):
        return confusion, 0
    pred_valid = (p >= 0) & (p < num_classes)
    invalid_preds = int(np.sum(ref_valid & (~pred_valid)))
    valid = ref_valid & pred_valid
    if not np.any(valid):
        return confusion, invalid_preds
    p_v = p[valid].astype(np.int64)
    t_v = t[valid].astype(np.int64)
    idx = t_v * num_classes + p_v
    counts = np.bincount(idx, minlength=num_classes * num_classes)
    confusion += counts.reshape(num_classes, num_classes)
    return confusion, invalid_preds


def compute_water_report(water_confusion: np.ndarray) -> dict[str, float | int | None]:
    """Compute exact 4x4 water subgroup rates matching shadowsense_water_audit.py."""
    m = np.asarray(water_confusion, dtype=np.int64)
    total = int(m.sum())
    clear = int(m[CLEAR].sum())
    negative = int(total - m[SHADOW].sum())
    false_shadow = int(m[:, SHADOW].sum() - m[SHADOW, SHADOW])

    def _rate(num: int, den: int) -> float | None:
        return float(num / den) if den > 0 else None

    return {
        "water_valid_pixels": total,
        "reference_clear_water": clear,
        "reference_nonshadow_water": negative,
        "false_shadow_on_water": false_shadow,
        "clear_water_retention": _rate(int(m[CLEAR, CLEAR]), clear),
        "clear_water_lost_to_shadow": _rate(int(m[CLEAR, SHADOW]), clear),
        "clear_water_lost_to_cloud": _rate(int(m[CLEAR, THICK_CLOUD] + m[CLEAR, THIN_CLOUD]), clear),
        "water_fp_rate": _rate(false_shadow, negative),
        "shadow_false_positive_rate_on_water": _rate(false_shadow, negative),
        "water_shadow_proxy": _rate(total - false_shadow, total),
    }


def compute_metrics_from_confusion(
    confusion: np.ndarray,
    water_confusion: np.ndarray | None = None,
    water_shadow_fp: int = 0,
    water_valid_pixels: int = 0,
    invalid_predictions: int = 0,
) -> dict[str, float | int | None]:
    """Compute shadow IoU, Dice, Precision, Recall, mIoU, and true 4x4 water metrics."""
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

    if water_confusion is not None:
        water_fields = compute_water_report(water_confusion)
    else:
        wfp = float(water_shadow_fp / water_valid_pixels) if water_valid_pixels > 0 else None
        water_fields = {
            "water_valid_pixels": int(water_valid_pixels),
            "reference_clear_water": None,
            "reference_nonshadow_water": None,
            "false_shadow_on_water": int(water_shadow_fp) if water_valid_pixels > 0 else None,
            "clear_water_retention": float(1.0 - wfp) if wfp is not None else None,
            "clear_water_lost_to_shadow": None,
            "clear_water_lost_to_cloud": None,
            "water_fp_rate": wfp,
            "shadow_false_positive_rate_on_water": wfp,
            "water_shadow_proxy": float(1.0 - wfp) if wfp is not None else None,
        }

    return {
        "shadow_iou": shadow_iou,
        "shadow_dice": shadow_dice,
        "shadow_precision": shadow_precision,
        "shadow_recall": shadow_recall,
        "miou": miou,
        "accuracy": accuracy,
        "valid_pixels": total_valid,
        "invalid_predictions": int(invalid_predictions),
        "shadow_tp": int(tp_s),
        "shadow_fp": int(fp_s),
        "shadow_fn": int(fn_s),
        **water_fields,
    }


@dataclass
class ConfusionAccumulator:
    """Tracks global and per-ROI 4x4 confusion matrices across all pixels and water pixels."""

    num_classes: int = 4
    ignore_index: int = IGNORE
    global_confusion: np.ndarray = field(init=False)
    water_confusion: np.ndarray = field(init=False)
    roi_confusions: dict[str, np.ndarray] = field(default_factory=dict)
    roi_water_confusions: dict[str, np.ndarray] = field(default_factory=dict)
    invalid_predictions: int = 0
    roi_invalid_predictions: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.global_confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.water_confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        roi_id: str,
        water_mask: np.ndarray | None = None,
    ) -> None:
        pred_arr = np.asarray(pred)
        tgt_arr = np.asarray(target)

        _, inv_all = update_confusion(
            self.global_confusion,
            pred_arr,
            tgt_arr,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        self.invalid_predictions += inv_all

        if roi_id not in self.roi_confusions:
            self.roi_confusions[roi_id] = np.zeros(
                (self.num_classes, self.num_classes), dtype=np.int64
            )
            self.roi_water_confusions[roi_id] = np.zeros(
                (self.num_classes, self.num_classes), dtype=np.int64
            )
            self.roi_invalid_predictions[roi_id] = 0

        _, inv_roi = update_confusion(
            self.roi_confusions[roi_id],
            pred_arr,
            tgt_arr,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )
        self.roi_invalid_predictions[roi_id] += inv_roi

        if water_mask is not None:
            w_bool = np.asarray(water_mask, dtype=bool)
            tgt_water = np.where(w_bool, tgt_arr, self.ignore_index)
            update_confusion(
                self.water_confusion,
                pred_arr,
                tgt_water,
                num_classes=self.num_classes,
                ignore_index=self.ignore_index,
            )
            update_confusion(
                self.roi_water_confusions[roi_id],
                pred_arr,
                tgt_water,
                num_classes=self.num_classes,
                ignore_index=self.ignore_index,
            )

    def compute(self) -> dict[str, float | int | None]:
        return compute_metrics_from_confusion(
            self.global_confusion,
            water_confusion=self.water_confusion,
            invalid_predictions=self.invalid_predictions,
        )

    def to_confusion_dict(self) -> dict[str, object]:
        """Serialize global and per-ROI 4x4 confusion matrices for all and water pixels."""
        return {
            "global_confusion_4x4": self.global_confusion.tolist(),
            "water_confusion_4x4": self.water_confusion.tolist(),
            "per_roi": {
                roi: {
                    "all_confusion_4x4": self.roi_confusions[roi].tolist(),
                    "water_confusion_4x4": self.roi_water_confusions[roi].tolist(),
                    "invalid_predictions": int(self.roi_invalid_predictions.get(roi, 0)),
                    "water_metrics": compute_water_report(self.roi_water_confusions[roi]),
                }
                for roi in sorted(self.roi_confusions.keys())
            },
        }
