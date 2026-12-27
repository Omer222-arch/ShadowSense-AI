"""End-to-end smoke test: synthetic audit -> train B1 & B4 -> evaluate -> export -> FastAPI (§6, §9, §10)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from scripts.audit import audit_manifest, generate_smoke_dataset
from scripts.evaluate import evaluate_checkpoint
from scripts.train import train_from_config
from shadowsense.data.loader import read_geotiff
from shadowsense.data.registry import load_manifest
from shadowsense.inference import load_model_from_checkpoint, resolve_registered_artifact
import json
import pytest
import torch


def test_end_to_end_smoke_pipeline_and_api(tmp_path: Path) -> None:
    data_dir = tmp_path / "smoke_data"
    manifest_path = tmp_path / "smoke_manifest.parquet"
    db_path = tmp_path / "registry.db"
    runs_dir = tmp_path / "runs"
    artifacts_dir = tmp_path / "artifacts"

    # 1. Generate & audit synthetic Sentinel-2 dataset
    generate_smoke_dataset(
        output_dir=data_dir,
        manifest_path=manifest_path,
        db_path=db_path,
        seed=42,
        size=64,
    )
    audit_summary = audit_manifest(manifest_path, db_path=db_path)
    assert audit_summary["num_patches"] == 16
    assert audit_summary["num_rois"] == 8
    assert audit_summary["missing_or_invalid_angles"] == 1

    # 2. Train baseline B1 (2 epochs, deterministic)
    base_cfg = {
        "experiment_name": "smoke_b1",
        "variant": "B1_unet",
        "backbone": "unet",
        "base_channels": 8,
        "pixel_m": 10.0,
        "radiometric_scale": 10000.0,
        "crop_size": 64,
        "batch_size": 4,
        "epochs": 2,
        "patience": 2,
        "lr": 1e-3,
        "weight_decay": 1e-4,
    }
    b1_summary = train_from_config(
        cfg=base_cfg,
        manifest_path=manifest_path,
        seed=42,
        fraction=1.0,
        output_dir=runs_dir,
        db_path=db_path,
        device_str="cpu",
    )
    b1_ckpt = Path(b1_summary["checkpoint_path"])
    assert b1_ckpt.exists()

    # 3. Train frozen-baseline soft residual B4 (2 epochs)
    hyb_cfg = {
        **base_cfg,
        "experiment_name": "smoke_b4",
        "variant": "B4_soft_residual",
        "heights_m": [200.0, 250.0, 300.0],
        "freeze_backbone": True,
        "baseline_checkpoint": str(b1_ckpt),
    }
    b4_summary = train_from_config(
        cfg=hyb_cfg,
        manifest_path=manifest_path,
        seed=42,
        fraction=1.0,
        output_dir=runs_dir,
        db_path=db_path,
        device_str="cpu",
    )
    b4_ckpt = Path(b4_summary["checkpoint_path"])
    assert b4_ckpt.exists()

    # 4. Evaluate on locked test split
    df = load_manifest(manifest_path)
    eval_res, _ = evaluate_checkpoint(b4_ckpt, df, split="test", device="cpu", n_bootstrap=50)
    assert eval_res["valid_pixels"] > 0
    assert eval_res["water_fp_rate"] is not None

    # 5. Test FastAPI service contract (§6)
    app = create_app(manifest_path=manifest_path, models_dir=runs_dir, artifacts_dir=artifacts_dir)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_patches = client.get("/patches?split=test")
    assert r_patches.status_code == 200
    items = r_patches.json()["items"]
    assert len(items) == 4

    # Test valid geometry patch and missing-angle fallback patch
    model_id = b4_ckpt.parent.name
    r_pred_ok = client.post("/predict", json={"patch_id": "roi_te_01_p00", "model_id": model_id})
    assert r_pred_ok.status_code == 200
    pred_ok = r_pred_ok.json()
    assert pred_ok["geometry_status"] == "available"
    assert "context_coverage" in pred_ok and 0.0 <= pred_ok["context_coverage"] <= 1.0
    assert "zero_support_fraction" in pred_ok
    assert "checkpoint_sha256" in pred_ok and len(pred_ok["checkpoint_sha256"]) == 64
    assert pred_ok["original_shape"] == [6, 64, 64]

    r_pred_fallback = client.post("/predict", json={"patch_id": "roi_te_02_p01", "model_id": model_id})
    assert r_pred_fallback.status_code == 200
    pred_fb = r_pred_fallback.json()
    assert pred_fb["geometry_status"] == "spectral_fallback"

    # Retrieve run metadata and GeoTIFF artifact
    r_run = client.get(f"/runs/{pred_ok['run_id']}")
    assert r_run.status_code == 200
    assert r_run.json()["patch_id"] == "roi_te_01_p00"

    r_art = client.get(f"/artifacts/{pred_ok['mask_artifact']}")
    assert r_art.status_code == 200
    art_path = tmp_path / "downloaded_mask.tif"
    art_path.write_bytes(r_art.content)
    arr, meta = read_geotiff(art_path)
    assert arr.shape == (1, 64, 64)
    assert meta.crs is not None

    # Shared inference parity across entry points (CLI export / Streamlit vs FastAPI, Review p.2)
    from shadowsense.inference import run_patch_inference
    import numpy as np

    direct_row = df[df["patch_id"] == "roi_te_01_p00"].iloc[0]
    direct_res, direct_arrays = run_patch_inference(
        patch_row=direct_row,
        checkpoint_path=b4_ckpt,
        model_id=model_id,
        artifacts_dir=artifacts_dir,
        include_eval=True,
    )
    assert direct_res.geometry_status == pred_ok["geometry_status"]
    assert direct_res.context_coverage == pytest.approx(pred_ok["context_coverage"])
    assert direct_res.checkpoint_sha256 == pred_ok["checkpoint_sha256"]
    assert np.array_equal(arr[0], direct_arrays["pred_mask"])

    # Error policies (§6): 404 unknown IDs, 503 missing checkpoint
    assert client.get("/patches/nonexistent").status_code == 404
    assert client.get("/runs/nonexistent").status_code == 404
    assert client.get("/artifacts/nonexistent").status_code == 404
    assert client.post("/predict", json={"patch_id": "roi_te_01_p00", "model_id": "missing_model"}).status_code == 503

    # Security checks (Review p.4): path traversal out of artifacts_dir and untrusted checkpoint
    outside_file = tmp_path / "secret.tif"
    outside_file.write_bytes(b"secret")
    idx_path = artifacts_dir / "artifact_index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    idx_data["evil-id"] = str(outside_file.resolve())
    idx_path.write_text(json.dumps(idx_data), encoding="utf-8")
    assert resolve_registered_artifact("evil-id", artifacts_dir=artifacts_dir) is None
    assert client.get("/artifacts/evil-id").status_code == 404

    bad_ckpt = tmp_path / "untrusted.pt"
    torch.save({"config": {"variant": "UNKNOWN_BAD"}, "model_state_dict": {}}, bad_ckpt)
    with pytest.raises(ValueError, match="unknown variant"):
        load_model_from_checkpoint(bad_ckpt)
