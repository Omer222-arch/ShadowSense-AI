"""Unit tests for Phase D experiment configurations and B3 eval-only training path."""

from __future__ import annotations

from pathlib import Path

import yaml

from scripts.audit import generate_smoke_dataset
from scripts.eval_external_baselines import map_sen2cor_scl_to_shadowsense
from scripts.train import train_from_config
from shadowsense.data.loader import CLEAR, IGNORE, SHADOW, THICK_CLOUD, THIN_CLOUD
from shadowsense.models.fusion import MODEL_VARIANTS


def test_phase_d_configs_valid() -> None:
    expected = {
        "configs/baseline.yaml": "B1_unet",
        "configs/ssl.yaml": "B2_ssl_unet",
        "configs/hard_geometry.yaml": "B3_hard_geometry",
        "configs/hybrid.yaml": "B4_soft_residual",
        "configs/zero_prior.yaml": "B5_zero_prior",
        "configs/support_only.yaml": "B5_support_only",
        "configs/wrong_azimuth.yaml": "B6_wrong_azimuth",
        "configs/shuffled_cloud.yaml": "B6_shuffled_cloud",
    }
    for rel, variant in expected.items():
        cfg = yaml.safe_load(Path(rel).read_text(encoding="utf-8"))
        assert cfg["variant"] == variant
        assert cfg["variant"] in MODEL_VARIANTS


def test_b3_hard_geometry_frozen_baseline_training_path(tmp_path: Path) -> None:
    data_dir = tmp_path / "smoke"
    manifest = tmp_path / "manifest.parquet"
    db = tmp_path / "reg.db"
    generate_smoke_dataset(data_dir, manifest, db, seed=42, size=64)

    runs_dir = tmp_path / "runs"
    b1_cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text(encoding="utf-8"))
    b1_cfg["epochs"] = 1
    b1_cfg["crop_size"] = 64
    b1_sum = train_from_config(b1_cfg, manifest, seed=42, fraction=1.0, output_dir=runs_dir, db_path=db)

    b3_cfg = yaml.safe_load(Path("configs/hard_geometry.yaml").read_text(encoding="utf-8"))
    b3_cfg["baseline_checkpoint"] = b1_sum["checkpoint_path"]
    b3_sum = train_from_config(b3_cfg, manifest, seed=42, fraction=1.0, output_dir=runs_dir, db_path=db)
    assert b3_sum["variant"] == "B3_hard_geometry"
    assert Path(b3_sum["checkpoint_path"]).exists()


def test_sen2cor_scl_mapping() -> None:
    import numpy as np

    scl = np.array([[0, 1, 2, 3], [4, 6, 8, 10]], dtype=np.uint8)
    mapped = map_sen2cor_scl_to_shadowsense(scl)
    assert mapped.tolist() == [
        [IGNORE, IGNORE, CLEAR, SHADOW],
        [CLEAR, CLEAR, THICK_CLOUD, THIN_CLOUD],
    ]


def test_hash_verified_run_recovery_and_spatial_overlap_audit(tmp_path: Path) -> None:
    import json
    import pandas as pd
    import pytest
    from rasterio.transform import from_origin
    from scripts.audit import audit_manifest
    from scripts.run_phase_d import _run_or_load

    data_dir = tmp_path / "smoke"
    manifest = tmp_path / "manifest.parquet"
    db = tmp_path / "reg.db"
    generate_smoke_dataset(data_dir, manifest, db, seed=42, size=64)

    runs_dir = tmp_path / "runs"
    cfg_path = Path("configs/baseline.yaml")

    # 1. First run creates atomic summary with hashes; identical rerun resumes without re-training
    s1 = _run_or_load(cfg_path, manifest, seed=42, fraction=1.0, output_dir=runs_dir, db_path=db, epochs_override=1)
    assert "config_hash" in s1 and "checkpoint_sha256" in s1
    s2 = _run_or_load(cfg_path, manifest, seed=42, fraction=1.0, output_dir=runs_dir, db_path=db, epochs_override=1)
    assert s2["checkpoint_sha256"] == s1["checkpoint_sha256"]

    # 2. Modifying config (e.g., dice_weight) invalidates cached hash and triggers clean re-run
    s3 = _run_or_load(
        cfg_path, manifest, seed=42, fraction=1.0, output_dir=runs_dir, db_path=db, epochs_override=1, dice_weight=0.5
    )
    assert s3["config_hash"] != s1["config_hash"]

    # 3. Audit catches cross-split bounding-box overlap & computes per-split/nested budget counts
    summary = audit_manifest(manifest, db_path=db)
    assert "per_split_counts" in summary and "nested_train_budgets" in summary
    assert summary["nested_train_budgets"]["100%"]["patches"] >= summary["nested_train_budgets"]["25%"]["patches"]

    df = pd.read_parquet(manifest)
    bad_df = df.copy()
    train_tf = bad_df.loc[bad_df["split"] == "train", "transform"].iloc[0]
    tf_vals = json.loads(train_tf)
    # Shift test tile transform so it overlaps train tile without being identical
    overlap_tf = json.dumps(list(from_origin(tf_vals[2] + 50.0, tf_vals[5] - 50.0, 10.0, 10.0))[:6])
    test_idx = bad_df.index[bad_df["split"] == "test"][0]
    bad_df.loc[test_idx, "transform"] = overlap_tf
    bad_manifest = tmp_path / "overlap_manifest.parquet"
    bad_df.to_parquet(bad_manifest, index=False)
    with pytest.raises(ValueError, match="footprint intersection"):
        audit_manifest(bad_manifest, verify_checksums=False)

    # 4. Cross-UTM-zone footprint intersection check (WGS84 common frame, Audit P0)
    cross_df = df.copy()
    train_bbox_tf = json.loads(cross_df.loc[cross_df["split"] == "train", "transform"].iloc[0])
    # Same spot in Zone 33 (EPSG:32633) vs Zone 32 (EPSG:32632): 9°E, ~45°N overlaps across zones
    from rasterio.warp import transform_bounds
    wgs = transform_bounds("EPSG:32632", "EPSG:4326", train_bbox_tf[2], train_bbox_tf[5] - 640.0, train_bbox_tf[2] + 640.0, train_bbox_tf[5])
    z33 = transform_bounds("EPSG:4326", "EPSG:32633", *wgs)
    cross_df.loc[test_idx, "crs"] = "EPSG:32633"
    cross_df.loc[test_idx, "transform"] = json.dumps(list(from_origin(z33[0], z33[3], 10.0, 10.0))[:6])
    cross_manifest = tmp_path / "cross_zone_overlap.parquet"
    cross_df.to_parquet(cross_manifest, index=False)
    with pytest.raises(ValueError, match="common WGS84"):
        audit_manifest(cross_manifest, verify_checksums=False)
