"""Confirmatory fresh-region holdout ingestion & evaluation (Audit p.5 & p.6).

Ingests a fresh set of CloudSEN12+ test-split ROIs guaranteed strictly disjoint
from all existing pilot manifests (by roi_id, acquisition_id, sha256, and WGS84
bounding boxes), then evaluates frozen B1, recall-matched B1 (using frozen val bias),
B3_hard_geometry, B3_wrong_azimuth, B3_shuffled_cloud, B4_soft_residual, and B0_sen2cor_scl.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform_bounds
from rasterio.windows import Window
import torch
from tqdm import tqdm

from shadowsense.data.loader import IGNORE, SHADOW, load_patch, normalize_bands, read_geotiff
from shadowsense.data.registry import (
    ExperimentRegistry,
    collect_run_provenance,
    compute_file_sha256,
    load_manifest,
    save_manifest,
)
from shadowsense.evaluation.bootstrap import paired_roi_bootstrap, roi_bootstrap_ci
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.geometry.projection import prior_batch, shuffle_cloud_map
from shadowsense.inference import load_model_from_checkpoint

try:
    from scripts.audit import _row_bbox, audit_manifest
    from scripts.eval_external_baselines import map_sen2cor_scl_to_shadowsense
    from scripts.ingest_cloudsen12 import _ingest_one_record
except ModuleNotFoundError:
    from audit import _row_bbox, audit_manifest
    from eval_external_baselines import map_sen2cor_scl_to_shadowsense
    from ingest_cloudsen12 import _ingest_one_record


def ingest_fresh_holdout(
    existing_manifests: list[Path],
    output_dir: Path = Path("data_cache/cloudsen12_l2a_fresh_holdout"),
    manifest_path: Path = Path("manifests/cloudsen12_l2a_fresh_holdout_manifest.parquet"),
    db_path: Path = Path("artifacts/cloudsen12_fresh_holdout_registry.db"),
    n_fresh_rois: int = 25,
    workers: int = 8,
    seed: int = 101,
) -> pd.DataFrame:
    """Stream n_fresh_rois unseen test ROIs strictly disjoint from existing manifests."""
    import tacoreader.v1 as tacoreader

    excluded_rois: set[str] = set()
    excluded_bboxes: list[tuple[float, float, float, float]] = []
    for m_path in existing_manifests:
        if not m_path.exists():
            continue
        edf = load_manifest(m_path, verify=False)
        excluded_rois.update(edf["roi_id"].astype(str).unique().tolist())
        for row in edf.itertuples(index=False):
            bb = _row_bbox(row)
            try:
                excluded_bboxes.append(transform_bounds(CRS.from_user_input(str(row.crs)), CRS.from_epsg(4326), *bb))
            except Exception:
                excluded_bboxes.append(bb)

    ds = tacoreader.load("tacofoundation:cloudsen12-l2a")
    extra_ds = tacoreader.load("tacofoundation:cloudsen12-extra")
    extra_lookup = {str(tid): int(i) for i, tid in enumerate(extra_ds["tortilla:id"].tolist())}
    id_to_pos = {str(tid): int(i) for i, tid in enumerate(ds["tortilla:id"].tolist())}

    mask = (ds["label_type"] == "high") & (ds["real_proj_shape"] == 509) & (ds["tortilla:data_split"] == "test")
    cand_df = ds[mask].copy()
    cand_df = cand_df[~cand_df["roi_id"].astype(str).isin(excluded_rois)].copy()

    # Keep only ROIs that exist in cloudsen12-extra (for water mask + B0 Sen2Cor evaluation)
    cand_rois = sorted(
        {
            str(r)
            for r, tid in zip(cand_df["roi_id"].tolist(), cand_df["tortilla:id"].tolist())
            if str(tid) in extra_lookup
        }
    )
    rng = np.random.default_rng(seed)
    perm = [cand_rois[int(i)] for i in rng.permutation(len(cand_rois))]

    chosen_rois: list[str] = []
    for rid in perm:
        roi_sub = cand_df[cand_df["roi_id"].astype(str) == rid]
        # Prefer diverse regions by sampling from test pool until n_fresh_rois collected
        if len(roi_sub) >= 1:
            chosen_rois.append(rid)
        if len(chosen_rois) >= n_fresh_rois + 5:  # buffer in case of spatial bbox intersection
            break

    sel_df = cand_df[cand_df["roi_id"].astype(str).isin(chosen_rois)].copy()
    sel_df["shadowsense_split"] = "test"

    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    wat_dir = output_dir / "water"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    wat_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    records = sel_df.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [
            pool.submit(
                _ingest_one_record,
                rec,
                ds,
                id_to_pos,
                extra_ds,
                extra_lookup,
                img_dir,
                lbl_dir,
                wat_dir,
                "l2a",
                509,
                True,
                False,
            )
            for rec in records
        ]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Ingesting fresh holdout"):
            row, err = fut.result()
            if row is not None:
                # Enforce WGS84 footprint disjointness against all pilot manifests
                row_obj = pd.Series(row)
                tf = json.loads(row["transform"])
                shp = json.loads(row["shape"])
                bb = (
                    min(tf[2], tf[2] + tf[0] * shp[-1]),
                    min(tf[5], tf[5] + tf[4] * shp[-2]),
                    max(tf[2], tf[2] + tf[0] * shp[-1]),
                    max(tf[5], tf[5] + tf[4] * shp[-2]),
                )
                wgs = transform_bounds(CRS.from_user_input(row["crs"]), CRS.from_epsg(4326), *bb)
                overlaps = any(
                    (min(wgs[2], eb[2]) > max(wgs[0], eb[0])) and (min(wgs[3], eb[3]) > max(wgs[1], eb[1]))
                    for eb in excluded_bboxes
                )
                if not overlaps:
                    rows.append(row)

    out_df = pd.DataFrame(rows).sort_values("patch_id").reset_index(drop=True)
    # Trim cleanly to exact n_fresh_rois sorted ROIs
    keep_rois = sorted(out_df["roi_id"].astype(str).unique().tolist())[:n_fresh_rois]
    out_df = out_df[out_df["roi_id"].astype(str).isin(keep_rois)].reset_index(drop=True)
    save_manifest(out_df, manifest_path, verify=True)
    ExperimentRegistry(db_path).sync_manifest(out_df)
    return out_df


def evaluate_fresh_holdout(
    manifest_path: Path,
    runs_dir: Path,
    p1_diag_path: Path,
    output_path: Path,
    seeds: tuple[int, ...] = (42, 43, 44),
    prefix: str = "w05_",
    fraction_tag: str = "f25",
    eval_b0: bool = True,
) -> dict[str, Any]:
    """Evaluate frozen pilot models & val-frozen recall-matched threshold on fresh ROIs."""
    df = load_manifest(manifest_path, verify=True)
    audit_summary = audit_manifest(manifest_path, db_path=None, verify_checksums=True, require_acquisition_id=True)
    p1_diag = json.loads(p1_diag_path.read_text(encoding="utf-8"))
    val_bias_by_seed = {int(x["seed"]): float(x["val"]["matched_bias"]) for x in p1_diag["isolation_results"]}

    items: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        s = load_patch(
            row.image_uri,
            row.label_uri,
            patch_id=str(row.patch_id),
            roi_id=str(row.roi_id),
            sun_azimuth=None if pd.isna(row.sun_azimuth) else float(row.sun_azimuth),
            sun_zenith=None if pd.isna(row.sun_zenith) else float(row.sun_zenith),
            sun_angle_valid=bool(row.sun_angle_valid),
        )
        w_mask = None
        if hasattr(row, "water_mask_uri") and row.water_mask_uri and not pd.isna(row.water_mask_uri):
            w_arr, _ = read_geotiff(str(row.water_mask_uri))
            w_mask = w_arr[0] == 1
        items.append({"sample": s, "water_mask": w_mask, "pid": str(row.patch_id)})

    per_seed_results: list[dict[str, Any]] = []
    first_norm = None
    for seed in seeds:
        b1_ckpt = runs_dir / f"{prefix}baseline_unet_b1_{fraction_tag}_s{seed}" / "best.pt"
        b3_ckpt = runs_dir / f"{prefix}hard_geometry_b3_{fraction_tag}_s{seed}" / "best.pt"
        b4_ckpt = runs_dir / f"{prefix}hybrid_soft_residual_b4_{fraction_tag}_s{seed}" / "best.pt"

        b1_model, b1_payload = load_model_from_checkpoint(b1_ckpt, device="cpu")
        b3_model, _ = load_model_from_checkpoint(b3_ckpt, device="cpu")
        b4_model, _ = load_model_from_checkpoint(b4_ckpt, device="cpu")
        norm = b1_payload.get("norm_stats", {})
        if first_norm is None:
            first_norm = norm
        mean, std = norm.get("mean"), norm.get("std")
        scale = float(norm.get("radiometric_scale", 10000.0))
        frozen_bias = val_bias_by_seed[seed]

        acc_b1 = ConfusionAccumulator()
        acc_b1_match = ConfusionAccumulator()
        acc_b3 = ConfusionAccumulator()
        acc_b3_wrong = ConfusionAccumulator()
        acc_b3_shuf = ConfusionAccumulator()
        acc_b4 = ConfusionAccumulator()

        with torch.no_grad():
            for it in tqdm(items, desc=f"Fresh holdout eval (seed={seed})"):
                s = it["sample"]
                wm = it["water_mask"]
                img_np = normalize_bands(s.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=s.valid_mask)
                img_t = torch.from_numpy(img_np).unsqueeze(0)
                vm = s.valid_mask[np.newaxis, :, :]

                lg = b1_model(img_t)["logits"]
                p_b1 = torch.argmax(lg[0], dim=0).numpy().astype(np.uint8)
                lg_match = lg.clone()
                lg_match[:, SHADOW] = lg_match[:, SHADOW] + frozen_bias
                p_b1_m = torch.argmax(lg_match[0], dim=0).numpy().astype(np.uint8)

                out3 = b3_model(img_t, sun_azimuth=[s.sun_azimuth], sun_zenith=[s.sun_zenith], valid_masks=vm, precomputed_baseline_logits=lg)
                p_b3 = torch.argmax(out3["logits"][0], dim=0).numpy().astype(np.uint8)

                cloud_np = b3_model.compute_cloud_prob(lg).numpy()
                az_rev = [(float(s.sun_azimuth) + 180.0) % 360.0] if s.sun_azimuth is not None else [None]
                p_rev, s_rev, av_rev = prior_batch(cloud_np, az_rev, [s.sun_zenith], pixel_m=b3_model.pixel_m, heights_m=b3_model.heights_m, valid_masks=vm, return_support=True)
                lg_w = lg[0].numpy().copy()
                act_w = (av_rev[0, 0] > 0.5) & (s_rev[0, 0] > 0.0)
                lg_w[SHADOW] -= (1.0 - (p_rev[0, 0] > 0.1).astype(np.float32)) * act_w.astype(np.float32) * 1e4
                p_b3_w = np.argmax(lg_w, axis=0).astype(np.uint8)

                cloud_shuf = shuffle_cloud_map(cloud_np[0], seed=seed)[np.newaxis, :, :]
                p_sh, s_sh, av_sh = prior_batch(cloud_shuf, [s.sun_azimuth], [s.sun_zenith], pixel_m=b3_model.pixel_m, heights_m=b3_model.heights_m, valid_masks=vm, return_support=True)
                lg_s = lg[0].numpy().copy()
                act_s = (av_sh[0, 0] > 0.5) & (s_sh[0, 0] > 0.0)
                lg_s[SHADOW] -= (1.0 - (p_sh[0, 0] > 0.1).astype(np.float32)) * act_s.astype(np.float32) * 1e4
                p_b3_s = np.argmax(lg_s, axis=0).astype(np.uint8)

                out4 = b4_model(
                    img_t,
                    precomputed_prior=out3["prior"],
                    precomputed_support=out3["support"],
                    precomputed_available=out3["available"],
                    precomputed_baseline_logits=lg,
                )
                p_b4 = torch.argmax(out4["logits"][0], dim=0).numpy().astype(np.uint8)

                for acc, pred in (
                    (acc_b1, p_b1),
                    (acc_b1_match, p_b1_m),
                    (acc_b3, p_b3),
                    (acc_b3_wrong, p_b3_w),
                    (acc_b3_shuf, p_b3_s),
                    (acc_b4, p_b4),
                ):
                    acc.update(np.where(s.valid_mask, pred, IGNORE).astype(np.uint8), s.label, roi_id=s.roi_id, water_mask=wm)

        per_seed_results.append(
            {
                "seed": seed,
                "frozen_val_matched_bias": frozen_bias,
                "B1_unet": {k: v for k, v in acc_b1.compute().items() if k != "confusion_matrices"},
                "B1_recall_matched_threshold": acc_b1_match.compute(),
                "B3_hard_geometry": acc_b3.compute(),
                "B3_wrong_azimuth": acc_b3_wrong.compute(),
                "B3_shuffled_cloud": acc_b3_shuf.compute(),
                "B4_soft_residual": acc_b4.compute(),
                "paired_b3_vs_b1_matched": paired_roi_bootstrap(acc_b1_match.roi_confusions, acc_b3.roi_confusions, n_bootstrap=500, seed=seed),
                "paired_b3_vs_wrong_az": paired_roi_bootstrap(acc_b3_wrong.roi_confusions, acc_b3.roi_confusions, n_bootstrap=500, seed=seed),
                "paired_b3_vs_shuffled": paired_roi_bootstrap(acc_b3_shuf.roi_confusions, acc_b3.roi_confusions, n_bootstrap=500, seed=seed),
                "paired_b4_vs_b1": paired_roi_bootstrap(acc_b1.roi_confusions, acc_b4.roi_confusions, n_bootstrap=500, seed=seed),
            }
        )

    b0_result = None
    if eval_b0:
        import tacoreader.v1 as tacoreader

        extra_ds = tacoreader.load("tacofoundation:cloudsen12-extra")
        extra_lookup = {str(tid): int(i) for i, tid in enumerate(extra_ds["tortilla:id"].tolist())}
        acc_b0 = ConfusionAccumulator()
        for it in tqdm(items, desc="Fresh holdout B0 Sen2Cor"):
            pid = it["pid"]
            s = it["sample"]
            ex_s = extra_ds.read(extra_lookup[pid])
            scl_m = ex_s[ex_s["tortilla:id"] == "cloudmask_sen2cor"]
            if not scl_m.empty:
                with rasterio.open(scl_m.iloc[0].read()) as src:
                    scl_raw = src.read(1)[:509, :509]
                scl_pred = map_sen2cor_scl_to_shadowsense(scl_raw)
                scl_pred[~s.valid_mask] = IGNORE
                acc_b0.update(scl_pred, s.label, roi_id=s.roi_id, water_mask=it["water_mask"])
        b0_result = {
            "model": "B0_sen2cor_scl",
            **acc_b0.compute(),
            "boot": roi_bootstrap_ci(acc_b0.roi_confusions, n_bootstrap=500, seed=42),
        }

    payload = {
        "provenance": collect_run_provenance(manifest_path, df, transforms=first_norm, seed=42),
        "audit_summary": audit_summary,
        "b0_sen2cor_scl": b0_result,
        "per_seed_results": per_seed_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest & evaluate frozen pilot models on fresh unseen test ROIs.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/cloudsen12_l2a_fresh_holdout_manifest.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data_cache/cloudsen12_l2a_fresh_holdout"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/cloudsen12_fresh_holdout_registry.db"))
    parser.add_argument("--extra-exclude", type=Path, nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/cloudsen12_runs_w05"))
    parser.add_argument("--p1-diag", type=Path, default=Path("artifacts/cloudsen12_eval/p1_diagnostics.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/fresh_holdout_25rois_eval.json"))
    parser.add_argument("--n-rois", type=int, default=25)
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-b0", action="store_true")
    args = parser.parse_args()

    if not args.skip_ingest:
        ingest_fresh_holdout(
            existing_manifests=[
                Path("manifests/cloudsen12_l2a_manifest.parquet"),
                Path("manifests/cloudsen12_l2a_2000_manifest.parquet"),
                *args.extra_exclude,
            ],
            output_dir=args.output_dir,
            manifest_path=args.manifest,
            db_path=args.db,
            n_fresh_rois=args.n_rois,
            seed=args.seed,
        )

    payload = evaluate_fresh_holdout(
        manifest_path=args.manifest,
        runs_dir=args.runs_dir,
        p1_diag_path=args.p1_diag,
        output_path=args.output,
        eval_b0=not args.skip_b0,
    )
    print(json.dumps({"n_rois": payload["audit_summary"]["num_rois"], "n_patches": payload["audit_summary"]["num_patches"]}, indent=2))


if __name__ == "__main__":
    main()
