"""E06: Height-range, grid-spacing, and aggregation sensitivity evaluation on validation (§9.1, Review p.3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from shadowsense.data.loader import SHADOW, load_patch, normalize_bands, read_geotiff
from shadowsense.data.registry import collect_run_provenance, load_manifest
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.geometry.projection import prior_with_support
from shadowsense.inference import load_model_from_checkpoint


def evaluate_height_configs(
    checkpoint_path: Path,
    manifest_path: Path,
    split: str = "val",
    b3_mode: bool = False,
) -> dict[str, Any]:
    """Compare sparse vs dense (down to 100 m) height grids, bounds, and max vs mean vs weighted aggregation."""
    df = load_manifest(manifest_path, verify=True)
    sub = df[df["split"] == split].reset_index(drop=True)
    model, payload = load_model_from_checkpoint(checkpoint_path, device="cpu")
    norm_stats = payload.get("norm_stats", {})
    mean = norm_stats.get("mean")
    std = norm_stats.get("std")
    scale = float(norm_stats.get("radiometric_scale", 10000.0))

    # Cache backbone outputs once across all E06 sweeps
    cached: list[dict[str, Any]] = []
    with torch.no_grad():
        for row in sub.itertuples(index=False):
            sample = load_patch(
                image_uri=row.image_uri,
                label_uri=row.label_uri,
                patch_id=str(row.patch_id),
                roi_id=str(row.roi_id),
                sun_azimuth=None if pd.isna(row.sun_azimuth) else float(row.sun_azimuth),
                sun_zenith=None if pd.isna(row.sun_zenith) else float(row.sun_zenith),
                sun_angle_valid=bool(row.sun_angle_valid),
            )
            if sample.label is None:
                continue
            norm_img = normalize_bands(
                sample.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=sample.valid_mask
            )
            img_t = torch.from_numpy(norm_img).unsqueeze(0)
            baseline_logits = model.backbone(img_t)
            cloud_prob = model.compute_cloud_prob(baseline_logits)[0].numpy().astype(np.float32)

            water_mask = None
            if hasattr(row, "water_mask_uri") and row.water_mask_uri and not pd.isna(row.water_mask_uri):
                w_arr, _ = read_geotiff(row.water_mask_uri)
                water_mask = w_arr[0] == 1

            cached.append(
                {
                    "roi_id": sample.roi_id,
                    "img_t": img_t,
                    "baseline_logits": baseline_logits,
                    "cloud_prob": cloud_prob,
                    "valid_mask": sample.valid_mask,
                    "label": sample.label,
                    "water": water_mask,
                    "az": sample.sun_azimuth if sample.sun_angle_valid else None,
                    "zen": sample.sun_zenith if sample.sun_angle_valid else None,
                }
            )

    sweeps = [
        ("low_0.5_4km_8pts_max", [float(h) for h in range(500, 4500, 500)], "max"),
        ("sparse_0.5_8km_4pts_max", [1000.0, 3000.0, 5000.0, 8000.0], "max"),
        ("default_0.5_8km_16pts_max", [float(h) for h in range(500, 8500, 500)], "max"),
        ("dense_0.5_8km_31pts_250m_max", [float(h) for h in range(500, 8250, 250)], "max"),
        ("fine_0.5_8km_76pts_100m_max", [float(h) for h in range(500, 8100, 100)], "max"),
        ("wide_0.5_12km_24pts_max", [float(h) for h in range(500, 12500, 500)], "max"),
        ("default_0.5_8km_16pts_mean", [float(h) for h in range(500, 8500, 500)], "mean"),
        ("default_0.5_8km_16pts_weighted", [float(h) for h in range(500, 8500, 500)], "weighted"),
    ]

    results: list[dict[str, Any]] = []
    for name, heights, combine in sweeps:
        acc = ConfusionAccumulator()
        sup_list: list[float] = []
        with torch.no_grad():
            for it in cached:
                H, W = it["cloud_prob"].shape
                if it["az"] is not None and it["zen"] is not None:
                    p_np, s_np = prior_with_support(
                        it["cloud_prob"],
                        az_deg=it["az"],
                        zen_deg=it["zen"],
                        pixel_m=model.pixel_m,
                        heights_m=heights,
                        combine=combine,
                        valid_mask=it["valid_mask"],
                    )
                    av_np = np.ones((1, 1, H, W), dtype=np.float32)
                    sup_list.append(float(s_np[it["valid_mask"]].mean()))
                else:
                    p_np = np.zeros((H, W), dtype=np.float32)
                    s_np = np.zeros((H, W), dtype=np.float32)
                    av_np = np.zeros((1, 1, H, W), dtype=np.float32)

                if b3_mode:
                    lg = it["baseline_logits"].clone()
                    av_ok = av_np[0, 0] > 0.5
                    sup_ok = s_np > 0.0
                    keep = (p_np > 0.1) | (~(av_ok & sup_ok))
                    penalty = torch.from_numpy((~keep).astype(np.float32)) * 1e4
                    lg[0, SHADOW] = lg[0, SHADOW] - penalty
                    pred = torch.argmax(lg[0], dim=0).numpy().astype(np.uint8)
                else:
                    out = model(
                        it["img_t"],
                        precomputed_prior=torch.from_numpy(p_np[np.newaxis, np.newaxis, ...]),
                        precomputed_support=torch.from_numpy(s_np[np.newaxis, np.newaxis, ...]),
                        precomputed_available=torch.from_numpy(av_np),
                        precomputed_baseline_logits=it["baseline_logits"],
                    )
                    pred = torch.argmax(out["logits"][0], dim=0).numpy().astype(np.uint8)
                acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])

        res_entry = acc.compute()
        res_entry.pop("confusion_matrices", None)
        results.append(
            {
                "sweep": name,
                "n_heights": len(heights),
                "min_h_m": min(heights),
                "max_h_m": max(heights),
                "combine": combine,
                "mean_support": float(np.mean(sup_list)) if sup_list else 0.0,
                **res_entry,
            }
        )

    return {
        "provenance": collect_run_provenance(manifest_path, df, transforms=norm_stats, seed=payload.get("config", {}).get("seed")),
        "variant": "B3_hard_geometry" if b3_mode else model.variant,
        "checkpoint": str(checkpoint_path),
        "split": split,
        "sweeps": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E06 height-range and aggregation sensitivity sweep.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--b3-checkpoint", type=Path, default=None, help="Optional B3/B1 checkpoint for B3 height-step sweep.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/e06_height_sensitivity.json"))
    args = parser.parse_args()

    payload = evaluate_height_configs(args.checkpoint, args.manifest, split=args.split, b3_mode=False)
    if args.b3_checkpoint is not None:
        payload["b3_sweeps"] = evaluate_height_configs(args.b3_checkpoint, args.manifest, split=args.split, b3_mode=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
