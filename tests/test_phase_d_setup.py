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
        [CLEAR, CLEAR, CLEAR, SHADOW],
        [CLEAR, CLEAR, THICK_CLOUD, THIN_CLOUD],
    ]
