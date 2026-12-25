"""Unit tests for label validation, raster roundtrip, split integrity, and determinism (§5, §9)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from shadowsense.data.loader import (
    CLEAR,
    EXPECTED_BANDS,
    IGNORE,
    SHADOW,
    load_patch,
    read_geotiff,
    validate_labels,
    write_geotiff,
)
from shadowsense.data.registry import (
    ExperimentRegistry,
    compute_file_sha256,
    nested_train_groups,
    verify_split_integrity,
)


def test_unknown_label_rejected_or_mapped_to_ignore() -> None:
    bad_mask = np.array([[0, 1], [3, 99]], dtype=np.uint8)
    with pytest.raises(ValueError, match="Unknown label values"):
        validate_labels(bad_mask, allow_unknown=False)

    with pytest.warns(UserWarning, match="IGNORE=255"):
        mapped = validate_labels(bad_mask, allow_unknown=True)
    assert mapped[1, 1] == IGNORE
    assert mapped[0, 0] == CLEAR
    assert mapped[1, 0] == SHADOW


def test_raster_roundtrip_preserves_crs_transform_shape(tmp_path: Path) -> None:
    crs = CRS.from_epsg(32618)
    tf = from_origin(400000.0, 4500000.0, 10.0, 10.0)
    arr = np.arange(6 * 32 * 32, dtype=np.float32).reshape(6, 32, 32)
    out_path = tmp_path / "sample.tif"

    write_geotiff(out_path, arr, crs=crs, transform=tf, nodata=-9999.0, descriptions=EXPECTED_BANDS)
    read_arr, meta = read_geotiff(out_path)

    assert meta.crs == crs
    assert meta.transform == tf
    assert meta.shape == (6, 32, 32)
    assert meta.nodata == -9999.0
    assert meta.descriptions == EXPECTED_BANDS
    np.testing.assert_allclose(read_arr, arr)


def test_nodata_pixels_mapped_to_ignore_on_load(tmp_path: Path) -> None:
    crs = CRS.from_epsg(32632)
    tf = from_origin(500000.0, 5000000.0, 10.0, 10.0)
    img = np.full((6, 16, 16), 1000.0, dtype=np.float32)
    img[:, 0, :] = -9999.0  # Nodata strip
    lbl = np.full((16, 16), SHADOW, dtype=np.uint8)

    img_p = tmp_path / "img.tif"
    lbl_p = tmp_path / "lbl.tif"
    write_geotiff(img_p, img, crs=crs, transform=tf, nodata=-9999.0, descriptions=EXPECTED_BANDS)
    write_geotiff(lbl_p, lbl, crs=crs, transform=tf, nodata=IGNORE)

    sample = load_patch(img_p, lbl_p, patch_id="p1", roi_id="r1", sun_azimuth=45.0, sun_zenith=30.0)
    assert not np.any(sample.valid_mask[0, :])
    assert np.all(sample.valid_mask[1:, :])
    assert sample.label is not None
    assert np.all(sample.label[0, :] == IGNORE)
    assert np.all(sample.label[1:, :] == SHADOW)


def test_split_integrity_and_sqlite_constraints(tmp_path: Path) -> None:
    valid_sha = "a" * 64
    df = pd.DataFrame([
        {
            "patch_id": "p1",
            "roi_id": "roi_a",
            "acquisition_id": "acq_1",
            "split": "train",
            "image_uri": "a.tif",
            "label_uri": "a_m.tif",
            "crs": "EPSG:32632",
            "transform": "[10,0,0,0,-10,0]",
            "shape": "[6,32,32]",
            "sun_azimuth": 45.0,
            "sun_zenith": 30.0,
            "sun_angle_valid": True,
            "sha256": valid_sha,
        },
        {
            "patch_id": "p2",
            "roi_id": "roi_a",  # Same ROI leaked into val!
            "acquisition_id": "acq_2",
            "split": "val",
            "image_uri": "b.tif",
            "label_uri": "b_m.tif",
            "crs": "EPSG:32632",
            "transform": "[10,0,0,0,-10,0]",
            "shape": "[6,32,32]",
            "sun_azimuth": 45.0,
            "sun_zenith": 30.0,
            "sun_angle_valid": True,
            "sha256": valid_sha,
        },
    ])
    with pytest.raises(ValueError, match="ROI leakage"):
        verify_split_integrity(df)

    # Fix ROI, test acquisition leakage
    df.loc[1, "roi_id"] = "roi_b"
    df.loc[1, "acquisition_id"] = "acq_1"
    with pytest.raises(ValueError, match="Acquisition leakage"):
        verify_split_integrity(df)

    # Fix ROI, test acquisition leakage
    df.loc[1, "roi_id"] = "roi_b"
    df.loc[1, "acquisition_id"] = "acq_1"
    with pytest.raises(ValueError, match="Acquisition leakage"):
        verify_split_integrity(df)

    # Fix acquisition, test cross-split sha256 content duplication
    df.loc[1, "acquisition_id"] = "acq_2"
    with pytest.raises(ValueError, match="Duplicate raster content"):
        verify_split_integrity(df)

    # Give val distinct sha256 and test SQLite registry constraints
    df.loc[1, "sha256"] = "c" * 64
    verify_split_integrity(df)

    reg = ExperimentRegistry(tmp_path / "reg.db")
    reg.sync_manifest(df)
    with pytest.raises(ValueError, match="Malformed sha256"):
        reg.register_patch("p3", "roi_a", "c.tif", "short_hash")
    with pytest.raises(ValueError, match="Malformed config_hash"):
        reg.record_run("r1", config_hash="", model_hash="a" * 64, status="complete")
    with pytest.raises(ValueError, match="Malformed model_hash"):
        reg.record_run("r1", config_hash="a" * 64, model_hash="bad", status="complete")


def test_nested_train_groups_seed_determinism() -> None:
    valid_sha = "b" * 64
    rows = []
    for i in range(10):
        rows.append({
            "patch_id": f"p_{i}",
            "roi_id": f"roi_{i}",
            "split": "train",
            "image_uri": f"{i}.tif",
            "label_uri": f"{i}_m.tif",
            "crs": "EPSG:32632",
            "transform": "[10,0,0,0,-10,0]",
            "shape": "[6,32,32]",
            "sun_azimuth": 45.0,
            "sun_zenith": 30.0,
            "sun_angle_valid": True,
            "sha256": valid_sha,
        })
    df = pd.DataFrame(rows)

    g10 = set(nested_train_groups(df, 0.10, seed=123))
    g25 = set(nested_train_groups(df, 0.25, seed=123))
    g50 = set(nested_train_groups(df, 0.50, seed=123))
    g100 = set(nested_train_groups(df, 1.00, seed=123))

    assert g10 <= g25 <= g50 <= g100
    assert len(g100) == 10
    # Exact determinism across repeated calls
    assert nested_train_groups(df, 0.25, seed=123) == nested_train_groups(df, 0.25, seed=123)
