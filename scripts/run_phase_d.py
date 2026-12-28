"""Phase D experiment matrix runner (E01, E03, E04, E07) with resumable checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from shadowsense.data.registry import (
    compute_dict_sha256,
    compute_file_sha256,
    compute_manifest_digest,
    load_manifest,
)

try:
    from scripts.train import train_from_config
except ModuleNotFoundError:
    from train import train_from_config


def _run_or_load(
    cfg_path: Path,
    manifest_path: Path,
    seed: int,
    fraction: float,
    output_dir: Path,
    db_path: Path | None,
    baseline_checkpoint: Path | None = None,
    epochs_override: int | None = None,
    use_class_weights: bool | None = None,
    dice_weight: float | None = None,
    exp_prefix: str = "",
    overwrite: bool = False,
    sampling_seed: int | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if baseline_checkpoint is not None:
        cfg["baseline_checkpoint"] = str(baseline_checkpoint)
    if epochs_override is not None:
        cfg["epochs"] = int(epochs_override)
    if use_class_weights is not None:
        cfg["use_class_weights"] = bool(use_class_weights)
    if dice_weight is not None:
        cfg["dice_weight"] = float(dice_weight)
    if sampling_seed is not None:
        cfg["sampling_seed"] = int(sampling_seed)
    if exp_prefix:
        cfg["experiment_name"] = f"{exp_prefix}_{cfg.get('experiment_name', cfg['variant'])}"

    run_name = f"{cfg.get('experiment_name', cfg['variant'])}_f{int(round(fraction * 100))}_s{seed}"
    summary_path = output_dir / run_name / "summary.json"
    ckpt_path = output_dir / run_name / "best.pt"
    if not overwrite and summary_path.exists() and ckpt_path.exists():
        cached = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_manifest_digest = compute_manifest_digest(load_manifest(manifest_path, verify=False))
        expected_cfg_hash = compute_dict_sha256(cfg)
        expected_base_sha = compute_file_sha256(baseline_checkpoint) if baseline_checkpoint is not None else ""
        actual_ckpt_sha = compute_file_sha256(ckpt_path)
        hashes_match = (
            cached.get("manifest_digest") == expected_manifest_digest
            and cached.get("config_hash") == expected_cfg_hash
            and cached.get("checkpoint_sha256") == actual_ckpt_sha
            and cached.get("baseline_checkpoint_sha256", "") == expected_base_sha
        )
        if hashes_match:
            print(f"[skip] {run_name} verified at {summary_path}", flush=True)
            return cached
        print(f"[rerun] {run_name} hash mismatch; retraining for clean recovery", flush=True)

    return train_from_config(
        cfg=cfg,
        manifest_path=manifest_path,
        seed=seed,
        fraction=fraction,
        output_dir=output_dir,
        db_path=db_path,
        sampling_seed=sampling_seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase D experiments (B1, B3, B4, B5, B6).")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/cloudsen12_l2a_manifest.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/cloudsen12_runs"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/cloudsen12_registry.db"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.25, 1.0])
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["B1", "B4"],
        choices=["B1", "B3", "B4", "B5", "B5_support", "B6", "B6_shuffled"],
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch cap override for all runs.")
    parser.add_argument("--use-class-weights", action="store_true", help="Enable train-only inverse-frequency class weights.")
    parser.add_argument("--dice-weight", type=float, default=None, help="Optional soft Dice loss weight override.")
    parser.add_argument("--exp-prefix", type=str, default="", help="Optional prefix for experiment_name.")
    parser.add_argument("--sampling-seed", type=int, default=None, help="Optional fixed ROI sampling seed separate from model seeds.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg_map = {
        "B1": Path("configs/baseline.yaml"),
        "B3": Path("configs/hard_geometry.yaml"),
        "B4": Path("configs/hybrid.yaml"),
        "B5": Path("configs/zero_prior.yaml"),
        "B5_support": Path("configs/support_only.yaml"),
        "B6": Path("configs/wrong_azimuth.yaml"),
        "B6_shuffled": Path("configs/shuffled_cloud.yaml"),
    }

    cw_override = True if args.use_class_weights else None
    summaries: list[dict[str, Any]] = []
    for seed in args.seeds:
        for frac in args.fractions:
            b1_summary = _run_or_load(
                cfg_path=cfg_map["B1"],
                manifest_path=args.manifest,
                seed=seed,
                fraction=frac,
                output_dir=args.output_dir,
                db_path=args.db,
                epochs_override=args.epochs,
                use_class_weights=cw_override,
                dice_weight=args.dice_weight,
                exp_prefix=args.exp_prefix,
                overwrite=args.overwrite,
                sampling_seed=args.sampling_seed,
            )
            summaries.append(b1_summary)
            b1_ckpt = Path(b1_summary["checkpoint_path"])

            for v in args.variants:
                if v == "B1":
                    continue
                s = _run_or_load(
                    cfg_path=cfg_map[v],
                    manifest_path=args.manifest,
                    seed=seed,
                    fraction=frac,
                    output_dir=args.output_dir,
                    db_path=args.db,
                    baseline_checkpoint=b1_ckpt,
                    epochs_override=args.epochs,
                    use_class_weights=cw_override,
                    dice_weight=args.dice_weight,
                    exp_prefix=args.exp_prefix,
                    overwrite=args.overwrite,
                    sampling_seed=args.sampling_seed,
                )
                summaries.append(s)

    print(json.dumps({"completed_runs": len(summaries), "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
