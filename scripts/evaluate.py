"""Evaluation and paired ROI-cluster bootstrap comparison script (§2.6, §9, §9.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from shadowsense.data.loader import IGNORE, load_patch, normalize_bands, read_geotiff
from shadowsense.data.registry import (
    collect_run_provenance,
    compute_dict_sha256,
    compute_file_sha256,
    load_manifest,
)
from shadowsense.evaluation.bootstrap import paired_roi_bootstrap, roi_bootstrap_ci
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.inference import load_model_from_checkpoint


def evaluate_checkpoint(
    checkpoint_path: Path,
    manifest_df: pd.DataFrame,
    split: str = "val",
    device: str = "cpu",
    n_bootstrap: int = 500,
    seed: int = 42,
) -> tuple[dict[str, Any], ConfusionAccumulator]:
    """Evaluate a checkpoint on a split and compute ROI-cluster bootstrap CIs."""
    split_df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
    if split_df.empty:
        raise ValueError(f"No patches found for split={split!r}")

    model, payload = load_model_from_checkpoint(checkpoint_path, device=device)
    norm_stats = payload.get("norm_stats", {})
    mean = norm_stats.get("mean")
    std = norm_stats.get("std")
    scale = float(norm_stats.get("radiometric_scale", 10000.0))

    acc = ConfusionAccumulator()
    with torch.no_grad():
        for row in split_df.itertuples(index=False):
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
                sample.image,
                mean=mean,
                std=std,
                radiometric_scale=scale,
                valid_mask=sample.valid_mask,
            )
            img_t = torch.from_numpy(norm_img).unsqueeze(0).to(device)
            az = [sample.sun_azimuth] if sample.sun_angle_valid else [None]
            zen = [sample.sun_zenith] if sample.sun_angle_valid else [None]
            out = model(
                img_t,
                sun_azimuth=az,
                sun_zenith=zen,
                valid_masks=sample.valid_mask[np.newaxis, :, :],
            )
            pred = torch.argmax(out["logits"][0], dim=0).cpu().numpy().astype(np.uint8)

            water_mask = None
            if hasattr(row, "water_mask_uri") and row.water_mask_uri and not pd.isna(row.water_mask_uri):
                w_arr, _ = read_geotiff(row.water_mask_uri)
                water_mask = w_arr[0] == 1

            pred_scored = np.where(sample.valid_mask, pred, IGNORE).astype(np.uint8)
            acc.update(pred_scored, sample.label, roi_id=sample.roi_id, water_mask=water_mask)

    metrics = acc.compute()
    boot = roi_bootstrap_ci(acc.roi_confusions, metric_key="shadow_iou", n_bootstrap=n_bootstrap, seed=seed)
    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": compute_file_sha256(checkpoint_path),
        "config_sha256": compute_dict_sha256(payload.get("config", {})),
        "variant": model.variant,
        "split": split,
        "seed": payload.get("config", {}).get("seed"),
        "sampling_seed": payload.get("config", {}).get("sampling_seed", payload.get("config", {}).get("seed")),
        "label_fraction": payload.get("config", {}).get("label_fraction"),
        **metrics,
        "iou_boot_ci_low": boot["ci_low"],
        "iou_boot_ci_high": boot["ci_high"],
        "n_rois": boot["n_rois"],
        "confusion_matrices": acc.to_confusion_dict(),
    }
    return result, acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ShadowSense checkpoints on val/test splits.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation_summary.json"))
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    df = load_manifest(args.manifest, verify=True)

    expanded_ckpts: list[Path] = []
    for p in args.checkpoints:
        if p.is_dir():
            expanded_ckpts.extend(sorted(p.rglob("best.pt")))
        else:
            expanded_ckpts.append(p)

    results: list[dict[str, Any]] = []
    accs: list[ConfusionAccumulator] = []
    for ckpt in expanded_ckpts:
        res, acc = evaluate_checkpoint(
            ckpt, df, split=args.split, device=args.device, n_bootstrap=args.n_bootstrap, seed=args.seed
        )
        results.append(res)
        accs.append(acc)

    paired_comparisons: list[dict[str, Any]] = []
    if len(results) >= 2:
        base_res, base_acc = results[0], accs[0]
        for other_res, other_acc in zip(results[1:], accs[1:]):
            diff = paired_roi_bootstrap(
                base_acc.roi_confusions,
                other_acc.roi_confusions,
                metric_key="shadow_iou",
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            )
            paired_comparisons.append(
                {
                    "model_a": Path(base_res["checkpoint"]).parent.name,
                    "model_b": Path(other_res["checkpoint"]).parent.name,
                    **diff,
                }
            )

    transforms_log = [
        {"norm_stats": res.get("norm_stats", payload.get("norm_stats", {}))}
        for res, payload in [(r, load_model_from_checkpoint(Path(r["checkpoint"]), device="cpu")[1]) for r in results[:1]]
    ] if results else []
    payload = {
        "provenance": collect_run_provenance(
            args.manifest,
            df,
            transforms=transforms_log,
            seed=args.seed,
            sampling_seed=results[0].get("sampling_seed") if results else None,
        ),
        "results": results,
        "paired_comparisons": paired_comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(args.output.with_suffix(".csv"), index=False)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
