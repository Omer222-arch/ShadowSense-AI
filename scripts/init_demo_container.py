"""Initialize lightweight container-local smoke data and checkpoints for Render/Docker deploys."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.audit import generate_smoke_dataset
from scripts.train import train_from_config


def main() -> None:
    root = Path(".")
    data_dir = root / "data_cache" / "smoke"
    manifest_path = root / "manifests" / "smoke_manifest.parquet"
    db_path = root / "artifacts" / "demo_registry.db"
    runs_dir = root / "artifacts" / "runs"

    generate_smoke_dataset(
        output_dir=data_dir,
        manifest_path=manifest_path,
        db_path=db_path,
        seed=42,
        size=128,
    )

    b1_cfg = {
        "experiment_name": "baseline_unet_b1",
        "variant": "B1_unet",
        "backbone": "unet",
        "base_channels": 16,
        "pixel_m": 10.0,
        "radiometric_scale": 10000.0,
        "crop_size": 128,
        "batch_size": 4,
        "epochs": 2,
        "patience": 2,
        "lr": 1e-3,
        "weight_decay": 1e-4,
    }
    b1_summary = train_from_config(
        cfg=b1_cfg,
        manifest_path=manifest_path,
        seed=42,
        fraction=1.0,
        output_dir=runs_dir,
        db_path=db_path,
        device_str="cpu",
    )

    b3_cfg = {
        "experiment_name": "hard_geometry_b3",
        "variant": "B3_hard_geometry",
        "backbone": "unet",
        "base_channels": 16,
        "pixel_m": 10.0,
        "radiometric_scale": 10000.0,
        "freeze_backbone": True,
        "baseline_checkpoint": b1_summary["checkpoint_path"],
        "crop_size": 128,
        "batch_size": 4,
        "epochs": 1,
        "patience": 1,
    }
    train_from_config(
        cfg=b3_cfg,
        manifest_path=manifest_path,
        seed=42,
        fraction=1.0,
        output_dir=runs_dir,
        db_path=db_path,
        device_str="cpu",
    )


if __name__ == "__main__":
    main()
