"""Shared local inference and GeoTIFF/artifact export service (§6, §8)."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from shadowsense.data.loader import (
    IGNORE,
    PatchSample,
    load_patch,
    normalize_bands,
    write_geotiff,
)
from shadowsense.data.registry import (
    ExperimentRegistry,
    compute_dict_sha256,
    compute_file_sha256,
    load_manifest,
)
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.geometry.projection import DEFAULT_HEIGHTS_M, detect_off_patch_context
from shadowsense.models.fusion import ShadowSenseModel
from shadowsense.models.unet import build_backbone


@dataclass
class InferenceResult:
    """Structured inference output matching §6 API contract and §8 dashboard needs."""

    run_id: str
    patch_id: str
    model_id: str
    variant: str
    geometry_status: str  # "available" | "spectral_fallback" | "spectral_only"
    geometry_reason: str
    partial_context: bool
    partial_context_warning: str | None
    mask_artifact: str
    probability_artifact: str
    mask_path: str
    probability_path: str
    metadata_path: str
    mode: str
    sun_azimuth: float | None
    sun_zenith: float | None
    valid_pixels: int
    eval_metrics: dict[str, Any] | None


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[ShadowSenseModel, dict[str, Any]]:
    """Reconstruct a ShadowSenseModel and its preprocessing metadata from checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    backbone_name = cfg.get("backbone", "unet")
    base_channels = int(cfg.get("base_channels", 32))
    variant = cfg.get("variant", "B4_soft_residual")
    heights_m = tuple(float(h) for h in cfg.get("heights_m", DEFAULT_HEIGHTS_M))
    pixel_m = float(cfg.get("pixel_m", 10.0))

    backbone = build_backbone(
        name=backbone_name,
        in_channels=6,
        num_classes=4,
        base_channels=base_channels,
    )
    model = ShadowSenseModel(
        backbone=backbone,
        variant=variant,
        pixel_m=pixel_m,
        heights_m=heights_m,
        combine=cfg.get("combine", "max"),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def _save_artifact_index(index_path: Path, entries: dict[str, str]) -> None:
    existing: dict[str, str] = {}
    if index_path.exists():
        existing = json.loads(index_path.read_text(encoding="utf-8"))
    existing.update(entries)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def resolve_registered_artifact(
    artifact_id: str,
    artifacts_dir: str | Path = "artifacts",
) -> Path | None:
    """Resolve an artifact ID strictly from the registered artifact index (§6 Error Policy)."""
    index_path = Path(artifacts_dir) / "artifact_index.json"
    if not index_path.exists():
        return None
    index = json.loads(index_path.read_text(encoding="utf-8"))
    rel_or_abs = index.get(artifact_id)
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    return p if p.exists() else None


def resolve_checkpoint(model_id: str, models_dir: str | Path = "artifacts/runs") -> Path:
    """Locate checkpoint file for a registered model_id."""
    base = Path(models_dir)
    candidates = [
        base / model_id / "best.pt",
        base / f"{model_id}.pt",
        Path(model_id),
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    raise FileNotFoundError(f"Missing checkpoint for model_id={model_id!r}")


def run_patch_inference(
    patch_row: pd.Series | dict[str, Any],
    checkpoint_path: str | Path,
    model_id: str,
    artifacts_dir: str | Path = "artifacts",
    run_id: str | None = None,
    device: str = "cpu",
    include_eval: bool = True,
) -> tuple[InferenceResult, dict[str, np.ndarray]]:
    """Run ShadowSense inference on a single patch and export aligned GeoTIFF artifacts.

    Reference labels are NEVER passed into the model; they are used solely to compute
    post-hoc evaluation metrics when `include_eval=True` and `label_uri` is available.
    """
    model, payload = load_model_from_checkpoint(checkpoint_path, device=device)
    norm_stats = payload.get("norm_stats", {})
    mean = norm_stats.get("mean")
    std = norm_stats.get("std")
    scale = float(norm_stats.get("radiometric_scale", 10000.0))

    label_uri = patch_row.get("label_uri") if include_eval else None
    sample: PatchSample = load_patch(
        image_uri=patch_row["image_uri"],
        label_uri=label_uri,
        patch_id=str(patch_row["patch_id"]),
        roi_id=str(patch_row["roi_id"]),
        sun_azimuth=None if pd.isna(patch_row.get("sun_azimuth")) else float(patch_row["sun_azimuth"]),
        sun_zenith=None if pd.isna(patch_row.get("sun_zenith")) else float(patch_row["sun_zenith"]),
        sun_angle_valid=bool(patch_row.get("sun_angle_valid", True)),
    )

    norm_img = normalize_bands(
        sample.image,
        mean=mean,
        std=std,
        radiometric_scale=scale,
        valid_mask=sample.valid_mask,
    )
    img_t = torch.from_numpy(norm_img).unsqueeze(0).to(device)

    az_in = [sample.sun_azimuth] if sample.sun_angle_valid else [None]
    zen_in = [sample.sun_zenith] if sample.sun_angle_valid else [None]

    with torch.no_grad():
        out = model(img_t, sun_azimuth=az_in, sun_zenith=zen_in)
        logits = out["logits"][0]
        probs = torch.softmax(logits, dim=0).cpu().numpy()
        pred_mask = torch.argmax(logits, dim=0).cpu().numpy().astype(np.uint8)
        cloud_prob = out["cloud_prob"][0].cpu().numpy().astype(np.float32)
        prior_map = out["prior"][0, 0].cpu().numpy().astype(np.float32)
        avail_val = float(out["available"][0, 0, 0, 0].cpu().item())

    # Apply nodata mask to output predictions
    pred_mask = np.where(sample.valid_mask, pred_mask, IGNORE).astype(np.uint8)
    shadow_prob = np.where(sample.valid_mask, probs[3], -1.0).astype(np.float32)

    if model.variant in {"B1_unet", "B2_ssl_unet"}:
        geometry_status = "spectral_only"
        geometry_reason = f"Model variant {model.variant} does not use geometric priors."
    elif model.variant == "B5_zero_prior":
        geometry_status = "spectral_only"
        geometry_reason = "Zero-prior parameter control (B5)."
    elif avail_val < 0.5:
        geometry_status = "spectral_fallback"
        geometry_reason = (
            "Missing or invalid solar zenith/azimuth metadata; "
            "ShadowFusion fell back to exact baseline spectral logits."
        )
    else:
        geometry_status = "available"
        geometry_reason = (
            f"Projected cloud probability over {len(model.heights_m)} heights "
            f"(az={sample.sun_azimuth:.1f} deg, zen={sample.sun_zenith:.1f} deg)."
        )

    partial_ctx = (
        detect_off_patch_context(
            sample.image.shape[1:],
            sample.sun_azimuth,
            sample.sun_zenith,
            pixel_m=model.pixel_m,
            max_height_m=max(model.heights_m) if model.heights_m else 8000.0,
        )
        if geometry_status == "available"
        else False
    )
    partial_warn = (
        "Source cloud may lie outside patch boundary for high clouds at current solar zenith."
        if partial_ctx
        else None
    )

    eval_metrics: dict[str, Any] | None = None
    if include_eval and sample.label is not None:
        acc = ConfusionAccumulator()
        acc.update(pred_mask, sample.label, roi_id=sample.roi_id)
        eval_metrics = acc.compute()

    rid = run_id or f"run-{uuid.uuid4().hex[:8]}"
    art_root = Path(artifacts_dir)
    export_dir = art_root / "exports" / rid
    export_dir.mkdir(parents=True, exist_ok=True)

    mask_art_id = f"mask-{rid}"
    prob_art_id = f"prob-{rid}"
    mask_path = export_dir / f"{mask_art_id}.tif"
    prob_path = export_dir / f"{prob_art_id}.tif"
    meta_path = export_dir / f"meta-{rid}.json"

    write_geotiff(
        mask_path,
        pred_mask,
        crs=sample.crs,
        transform=sample.transform,
        nodata=IGNORE,
        descriptions=("predicted_class",),
    )
    write_geotiff(
        prob_path,
        shadow_prob,
        crs=sample.crs,
        transform=sample.transform,
        nodata=-1.0,
        descriptions=("shadow_score",),
    )

    _save_artifact_index(
        art_root / "artifact_index.json",
        {
            mask_art_id: str(mask_path.resolve()),
            prob_art_id: str(prob_path.resolve()),
        },
    )

    result = InferenceResult(
        run_id=rid,
        patch_id=sample.patch_id,
        model_id=model_id,
        variant=model.variant,
        geometry_status=geometry_status,
        geometry_reason=geometry_reason,
        partial_context=partial_ctx,
        partial_context_warning=partial_warn,
        mask_artifact=mask_art_id,
        probability_artifact=prob_art_id,
        mask_path=str(mask_path),
        probability_path=str(prob_path),
        metadata_path=str(meta_path),
        mode="research_prototype",
        sun_azimuth=sample.sun_azimuth,
        sun_zenith=sample.sun_zenith,
        valid_pixels=int(sample.valid_mask.sum()),
        eval_metrics=eval_metrics,
    )

    ckpt_sha = compute_file_sha256(checkpoint_path)
    cfg_sha = compute_dict_sha256(payload.get("config", {}))
    meta_payload = asdict(result)
    meta_payload["checkpoint_sha256"] = ckpt_sha
    meta_payload["config_sha256"] = cfg_sha
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Optionally record in SQLite registry if present
    db_path = art_root / "registry.db"
    if db_path.exists():
        reg = ExperimentRegistry(db_path)
        reg.record_run(rid, config_hash=cfg_sha, model_hash=ckpt_sha, status="complete")

    arrays = {
        "image": sample.image,
        "valid_mask": sample.valid_mask,
        "pred_mask": pred_mask,
        "shadow_prob": shadow_prob,
        "cloud_prob": cloud_prob,
        "prior": prior_map,
    }
    if sample.label is not None:
        arrays["label"] = sample.label

    return result, arrays
