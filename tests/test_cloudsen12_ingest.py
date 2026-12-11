"""Offline unit tests for CloudSEN12+ ingestion helpers and invariants (§2.2, §5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shadowsense.data.cloudsen12 import (
    CLOUDSEN12_WATER_CLASS,
    extract_cloudsen12_patch_arrays,
    map_cloudsen12_split,
    select_stratified_rois,
)
from shadowsense.data.loader import CLEAR, IGNORE, SHADOW, THICK_CLOUD, THIN_CLOUD


def test_extract_l2a_strips_padding_maps_nodata_and_extracts_water() -> None:
    # 14 bands padded to 512x512 where real_shape=509
    raw_img = np.zeros((14, 512, 512), dtype=np.uint16)
    for b in range(14):
        raw_img[b, :509, :509] = 100 + b * 10

    # Mark 2x2 nodata corner inside 509x509
    raw_img[:, 10:12, 10:12] = 65535

    # Target has 0 in padded border, plus 1,2,3,99 inside 509x509
    raw_lbl = np.zeros((512, 512), dtype=np.uint8)
    raw_lbl[20:30, 20:30] = 1
    raw_lbl[30:40, 30:40] = 2
    raw_lbl[40:50, 40:50] = 3
    raw_lbl[50:55, 50:55] = 99  # CloudSEN12 nodata code

    raw_lc10 = np.full((512, 512), 10, dtype=np.uint8)
    raw_lc10[60:70, 60:70] = CLOUDSEN12_WATER_CLASS

    img, lbl, water = extract_cloudsen12_patch_arrays(
        raw_image=raw_img,
        raw_label=raw_lbl,
        product="l2a",
        real_shape=509,
        raw_nodata=65535,
        raw_lc10=raw_lc10,
    )

    assert img.shape == (6, 509, 509)
    # Expected L2A indices: (1, 2, 3, 7, 10, 11) -> values 110, 120, 130, 170, 200, 210
    assert img[:, 0, 0].tolist() == [110, 120, 130, 170, 200, 210]

    assert lbl is not None and lbl.shape == (509, 509)
    assert lbl[0, 0] == CLEAR
    assert lbl[25, 25] == THICK_CLOUD
    assert lbl[35, 35] == THIN_CLOUD
    assert lbl[45, 45] == SHADOW
    assert lbl[52, 52] == IGNORE
    assert lbl[10, 10] == IGNORE  # 65535 nodata mapped to IGNORE

    assert water is not None and water.shape == (509, 509)
    assert water[65, 65] == 1
    assert water[0, 0] == 0
    assert water[10, 10] == 255


def test_extract_l1c_band_indices() -> None:
    raw_img = np.zeros((13, 64, 64), dtype=np.uint16)
    for b in range(13):
        raw_img[b] = b + 1
    img, lbl, water = extract_cloudsen12_patch_arrays(
        raw_image=raw_img,
        raw_label=None,
        product="l1c",
        real_shape=60,
    )
    assert img.shape == (6, 60, 60)
    # Expected L1C indices: (1, 2, 3, 7, 11, 12) -> 1-based values [2, 3, 4, 8, 12, 13]
    assert img[:, 0, 0].tolist() == [2, 3, 4, 8, 12, 13]
    assert lbl is None
    assert water is None


def test_select_stratified_rois_enforces_split_and_acquisition_isolation() -> None:
    assert map_cloudsen12_split("validation") == "val"
    with pytest.raises(ValueError):
        map_cloudsen12_split("unknown_split")

    df = pd.DataFrame(
        [
            {"tortilla:id": "p1", "roi_id": "R1", "s2_id": "ACQ_1", "tortilla:data_split": "train", "label_type": "high", "real_proj_shape": 509},
            {"tortilla:id": "p2", "roi_id": "R2", "s2_id": "ACQ_SHARED", "tortilla:data_split": "train", "label_type": "high", "real_proj_shape": 509},
            {"tortilla:id": "p3", "roi_id": "R3", "s2_id": "ACQ_2", "tortilla:data_split": "validation", "label_type": "high", "real_proj_shape": 509},
            {"tortilla:id": "p4", "roi_id": "R4", "s2_id": "ACQ_SHARED", "tortilla:data_split": "test", "label_type": "high", "real_proj_shape": 509},
            {"tortilla:id": "p5", "roi_id": "R5", "s2_id": "ACQ_3", "tortilla:data_split": "train", "label_type": "scribble", "real_proj_shape": 509},
            {"tortilla:id": "p6", "roi_id": "R6", "s2_id": "ACQ_4", "tortilla:data_split": "train", "label_type": "high", "real_proj_shape": 2000},
        ]
    )

    selected = select_stratified_rois(
        df,
        max_train_rois=5,
        max_val_rois=5,
        max_test_rois=5,
        label_types=("high",),
        real_proj_shape=509,
        seed=42,
    )
    # R5 (scribble) and R6 (2000) filtered out; R4 keeps ACQ_SHARED in test so R2 is skipped in train
    assert set(selected["roi_id"]) == {"R1", "R3", "R4"}
    assert set(selected["shadowsense_split"]) == {"train", "val", "test"}
