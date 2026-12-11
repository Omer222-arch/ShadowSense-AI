"""CloudSEN12 / CloudSEN12+ ingestion helpers, band mapping, and ROI selection (§5)."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from shadowsense.data.loader import (
    CLEAR,
    IGNORE,
    SHADOW,
    THICK_CLOUD,
    THIN_CLOUD,
    validate_labels,
)

# Exact 0-based band indices in CloudSEN12+ TACO GeoTIFFs for ShadowSense's 6 bands:
# ("B02", "B03", "B04", "B08", "B11", "B12")
# - cloudsen12-l2a (14 bands): B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12,AOT,WVP
# - cloudsen12-l1c (13 bands): B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B10,B11,B12
CLOUDSEN12_L2A_BAND_INDICES: tuple[int, ...] = (1, 2, 3, 7, 10, 11)
CLOUDSEN12_L1C_BAND_INDICES: tuple[int, ...] = (1, 2, 3, 7, 11, 12)

CLOUDSEN12_LABEL_MAP: dict[int, int] = {
    0: CLEAR,
    1: THICK_CLOUD,
    2: THIN_CLOUD,
    3: SHADOW,
    99: IGNORE,
    255: IGNORE,
}

# ESA WorldCover 10m (lc10 in cloudsen12-extra) permanent water bodies class
CLOUDSEN12_WATER_CLASS = 80

_SPLIT_MAP: dict[str, str] = {
    "train": "train",
    "val": "val",
    "validation": "val",
    "test": "test",
}


def map_cloudsen12_split(raw_split: str) -> str:
    """Normalize CloudSEN12 split names ('validation' -> 'val') to ShadowSense splits."""
    key = str(raw_split).strip().lower()
    if key not in _SPLIT_MAP:
        raise ValueError(f"Unsupported CloudSEN12 split {raw_split!r}; expected one of {sorted(_SPLIT_MAP)}")
    return _SPLIT_MAP[key]


def get_cloudsen12_band_indices(product: str) -> tuple[int, ...]:
    """Return 0-based band indices for ('B02','B03','B04','B08','B11','B12')."""
    key = product.strip().lower()
    if key == "l2a":
        return CLOUDSEN12_L2A_BAND_INDICES
    if key == "l1c":
        return CLOUDSEN12_L1C_BAND_INDICES
    raise ValueError(f"Unknown CloudSEN12 product {product!r}; expected 'l2a' or 'l1c'.")


def extract_cloudsen12_patch_arrays(
    raw_image: np.ndarray,
    raw_label: np.ndarray | None,
    product: str = "l2a",
    real_shape: int | None = 509,
    raw_nodata: float | int | None = 65535,
    raw_lc10: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Extract 6 ShadowSense bands, strip CloudSEN12 zero-padding, and map labels.

    CloudSEN12+ pads 509x509 patches to 512x512 on the bottom/right edges with 0s
    while leaving target pixels as 0 (clear). Cropping to `real_shape` prevents
    artificial padding from being treated as clear surface pixels (§2.2).
    """
    img = np.asarray(raw_image)
    if img.ndim != 3:
        raise ValueError(f"Expected 3D (C, H, W) image array, got shape {img.shape}")

    band_indices = get_cloudsen12_band_indices(product)
    if img.shape[0] <= max(band_indices):
        raise ValueError(
            f"Image has only {img.shape[0]} bands; need index {max(band_indices)} for product={product!r}"
        )

    H, W = img.shape[1], img.shape[2]
    if real_shape is not None and real_shape > 0:
        if real_shape > H or real_shape > W:
            raise ValueError(f"real_shape={real_shape} exceeds raster dimensions {(H, W)}")
        crop_h, crop_w = int(real_shape), int(real_shape)
    else:
        crop_h, crop_w = H, W

    selected_img = img[list(band_indices), :crop_h, :crop_w].copy()

    # Track nodata pixels (e.g., 65535 in uint16 or non-finite in float)
    if np.issubdtype(selected_img.dtype, np.floating):
        valid_mask = np.all(np.isfinite(selected_img), axis=0)
    else:
        valid_mask = np.ones((crop_h, crop_w), dtype=bool)
    if raw_nodata is not None and np.isfinite(raw_nodata):
        valid_mask &= np.all(selected_img != raw_nodata, axis=0)

    clean_label: np.ndarray | None = None
    if raw_label is not None:
        lbl = np.asarray(raw_label)
        if lbl.ndim == 3 and lbl.shape[0] == 1:
            lbl = lbl[0]
        if lbl.ndim != 2:
            raise ValueError(f"Expected 2D label array, got shape {lbl.shape}")
        lbl_crop = lbl[:crop_h, :crop_w]
        clean_label = validate_labels(
            lbl_crop,
            label_map=CLOUDSEN12_LABEL_MAP,
            allow_unknown=False,
        )
        clean_label = clean_label.copy()
        clean_label[~valid_mask] = IGNORE

    water_mask: np.ndarray | None = None
    if raw_lc10 is not None:
        lc = np.asarray(raw_lc10)
        if lc.ndim == 3 and lc.shape[0] == 1:
            lc = lc[0]
        if lc.ndim != 2:
            raise ValueError(f"Expected 2D lc10 array, got shape {lc.shape}")
        lc_crop = lc[:crop_h, :crop_w]
        water_mask = (lc_crop == CLOUDSEN12_WATER_CLASS).astype(np.uint8)
        water_mask[~valid_mask] = 255

    return selected_img, clean_label, water_mask


def select_stratified_rois(
    df: pd.DataFrame,
    max_train_rois: int | None = 60,
    max_val_rois: int | None = 20,
    max_test_rois: int | None = 20,
    label_types: Sequence[str] = ("high",),
    real_proj_shape: int | None = 509,
    seed: int = 42,
) -> pd.DataFrame:
    """Filter CloudSEN12 metadata to a leak-free, ROI-stratified subset across splits.

    Guarantees no `roi_id` and no `s2_id` (acquisition) appears in more than one split.
    """
    work = df.copy()
    if "label_type" in work.columns and label_types:
        allowed_lt = {lt.strip().lower() for lt in label_types}
        work = work[work["label_type"].astype(str).str.lower().isin(allowed_lt)]

    if real_proj_shape is not None and "real_proj_shape" in work.columns:
        work = work[work["real_proj_shape"] == int(real_proj_shape)]

    split_col = "tortilla:data_split" if "tortilla:data_split" in work.columns else "split"
    work = work.copy()
    work["shadowsense_split"] = work[split_col].map(map_cloudsen12_split)

    # Drop any ROI that spans multiple official splits (defensive invariant)
    roi_split_counts = work.groupby("roi_id")["shadowsense_split"].nunique()
    valid_rois = set(roi_split_counts[roi_split_counts == 1].index)
    work = work[work["roi_id"].isin(valid_rois)].copy()

    rng = np.random.default_rng(int(seed))
    limits = {"train": max_train_rois, "val": max_val_rois, "test": max_test_rois}

    selected_parts: list[pd.DataFrame] = []
    used_acquisitions: set[str] = set()

    # Select test, then val, then train so held-out splits never lose acquisitions
    for split_name in ("test", "val", "train"):
        sub = work[work["shadowsense_split"] == split_name]
        if sub.empty:
            continue
        rois = sorted(sub["roi_id"].astype(str).unique().tolist())
        permuted = list(rng.permutation(rois))

        limit = limits[split_name]
        chosen_rois: list[str] = []
        for roi in permuted:
            if limit is not None and len(chosen_rois) >= limit:
                break
            roi_rows = sub[sub["roi_id"].astype(str) == roi]
            if "s2_id" in roi_rows.columns:
                acqs = set(roi_rows["s2_id"].dropna().astype(str).tolist())
                if acqs & used_acquisitions:
                    continue
                used_acquisitions.update(acqs)
            chosen_rois.append(roi)

        selected_parts.append(sub[sub["roi_id"].astype(str).isin(chosen_rois)])

    if not selected_parts:
        raise ValueError("No CloudSEN12 rows matched the requested filters.")

    out = pd.concat(selected_parts, ignore_index=True)
    return out
