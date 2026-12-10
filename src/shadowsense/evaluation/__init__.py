"""Aggregated segmentation metrics, water false-positive rate, and ROI-cluster bootstrap."""

from .bootstrap import paired_roi_bootstrap, roi_bootstrap_ci
from .metrics import (
    CLASS_NAMES,
    ConfusionAccumulator,
    compute_metrics_from_confusion,
    update_confusion,
)

__all__ = [
    "CLASS_NAMES",
    "ConfusionAccumulator",
    "compute_metrics_from_confusion",
    "paired_roi_bootstrap",
    "roi_bootstrap_ci",
    "update_confusion",
]
