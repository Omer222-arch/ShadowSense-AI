"""ROI-cluster bootstrap confidence intervals for IoU and paired model differences (§2.6, §9)."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from .metrics import compute_metrics_from_confusion


def roi_bootstrap_ci(
    roi_confusions: Mapping[str, np.ndarray],
    metric_key: str = "shadow_iou",
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute ROI-clustered bootstrap mean and percentile CI for a single model."""
    rois = sorted(roi_confusions.keys())
    if not rois:
        raise ValueError("Cannot bootstrap with zero ROIs.")

    rng = np.random.default_rng(int(seed))
    n_rois = len(rois)
    matrices = np.stack([roi_confusions[r] for r in rois], axis=0)

    point_val = float(compute_metrics_from_confusion(matrices.sum(axis=0))[metric_key] or 0.0)

    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_rois, size=n_rois)
        agg = matrices[idx].sum(axis=0)
        boot_vals[b] = float(compute_metrics_from_confusion(agg)[metric_key] or 0.0)

    lo = float(np.quantile(boot_vals, alpha / 2.0))
    hi = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    return {
        "point": point_val,
        "boot_mean": float(np.mean(boot_vals)),
        "boot_std": float(np.std(boot_vals, ddof=1)) if n_bootstrap > 1 else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "n_rois": n_rois,
        "n_bootstrap": int(n_bootstrap),
    }


def paired_roi_bootstrap(
    roi_confusions_a: Mapping[str, np.ndarray],
    roi_confusions_b: Mapping[str, np.ndarray],
    metric_key: str = "shadow_iou",
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired ROI-cluster bootstrap for difference (model_b - model_a) on identical ROIs."""
    common_rois = sorted(set(roi_confusions_a.keys()) & set(roi_confusions_b.keys()))
    if not common_rois:
        raise ValueError("No overlapping ROIs between model A and model B.")
    if set(roi_confusions_a.keys()) != set(roi_confusions_b.keys()):
        raise ValueError("Paired ROI bootstrap requires identical ROI sets for model A and model B.")

    rng = np.random.default_rng(int(seed))
    n_rois = len(common_rois)
    mat_a = np.stack([roi_confusions_a[r] for r in common_rois], axis=0)
    mat_b = np.stack([roi_confusions_b[r] for r in common_rois], axis=0)

    val_a = float(compute_metrics_from_confusion(mat_a.sum(axis=0))[metric_key] or 0.0)
    val_b = float(compute_metrics_from_confusion(mat_b.sum(axis=0))[metric_key] or 0.0)
    point_diff = val_b - val_a

    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_rois, size=n_rois)
        agg_a = mat_a[idx].sum(axis=0)
        agg_b = mat_b[idx].sum(axis=0)
        m_a = float(compute_metrics_from_confusion(agg_a)[metric_key] or 0.0)
        m_b = float(compute_metrics_from_confusion(agg_b)[metric_key] or 0.0)
        diffs[b] = m_b - m_a

    lo = float(np.quantile(diffs, alpha / 2.0))
    hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    # Two-sided bootstrap p-value approximation around 0
    p_le_zero = float(np.mean(diffs <= 0.0))
    p_ge_zero = float(np.mean(diffs >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))

    return {
        "point_a": val_a,
        "point_b": val_b,
        "diff_point": point_diff,
        "diff_boot_mean": float(np.mean(diffs)),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_two_sided,
        "n_rois": n_rois,
        "n_bootstrap": int(n_bootstrap),
    }
