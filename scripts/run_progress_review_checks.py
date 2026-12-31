"""Reproducible diagnostic checks addressing ShadowSense_AI_Progress_Review.pdf (29 Dec 2026).

Computes:
1. Cross-manifest overlap audit (ROI ID, acquisition ID, SHA-256, WGS84 footprint) across all 4 real manifests.
2. Exact UNet layer-by-layer architecture verification from checkpoint/code.
3. Validation-matched B1 vs B3 vs Reversed (+180 deg) vs Block-Shuffled vs Scene-Cloudiness control
   across 509 val, 509 test, fresh 25-ROI holdout, and 15-ROI confirm holdout (seeds 42-44),
   reporting actual held-out recall, precision, TP, FP, FN, CWR, water denominator, water-bearing ROIs,
   mean support, AND exact zero-support pixel fraction separately.
4. Leave-one-ROI-out (LOO) stability and paired ROI-cluster bootstrap CIs on the 25-ROI and 15-ROI holdouts.
5. B3 CPU inference latency profile on the exact same 10 val patches as B1 and B4.
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rasterio.warp import transform_bounds

from shadowsense.data.loader import CLEAR, SHADOW, load_patch, normalize_bands, read_geotiff
from shadowsense.data.registry import collect_run_provenance, compute_file_sha256, load_manifest
from shadowsense.evaluation.bootstrap import paired_roi_bootstrap
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.geometry.projection import (
    DEFAULT_HEIGHTS_M,
    block_shuffle_cloud_map,
    prior_with_support,
)
from shadowsense.inference import load_model_from_checkpoint
from shadowsense.models.unet import build_backbone


def cross_manifest_overlap_audit(manifests: dict[str, Path]) -> dict[str, Any]:
    """Verify zero ROI, acquisition, SHA-256, and WGS84 bbox overlap across all manifest pairs."""
    dfs = {k: load_manifest(v, verify=True) for k, v in manifests.items()}
    roi_bounds: dict[tuple[str, str, str], tuple[float, float, float, float]] = {}
    for mname, df in dfs.items():
        for row in df.drop_duplicates("roi_id").itertuples(index=False):
            tf = json.loads(row.transform) if isinstance(row.transform, str) else row.transform
            sh = json.loads(row.shape) if isinstance(row.shape, str) else row.shape
            H, W = int(sh[1]), int(sh[2])
            x0, y0 = float(tf[2]), float(tf[5])
            x1, y1 = x0 + float(tf[0]) * W, y0 + float(tf[4]) * H
            west, south, east, north = transform_bounds(
                row.crs, "EPSG:4326", min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
            )
            roi_bounds[(mname, str(row.roi_id), str(row.split))] = (west, south, east, north)

    pairs: list[dict[str, Any]] = []
    mnames = list(dfs.keys())
    for i in range(len(mnames)):
        for j in range(i + 1, len(mnames)):
            a, b = mnames[i], mnames[j]
            roi_ov = len(set(dfs[a]["roi_id"].astype(str)) & set(dfs[b]["roi_id"].astype(str)))
            acq_ov = len(
                set(dfs[a]["acquisition_id"].astype(str)) & set(dfs[b]["acquisition_id"].astype(str))
            )
            sha_ov = len(
                set(dfs[a]["sha256"].astype(str).str.lower())
                & set(dfs[b]["sha256"].astype(str).str.lower())
            )
            geo_ov = 0
            ka = [k for k in roi_bounds if k[0] == a]
            kb = [k for k in roi_bounds if k[0] == b]
            for k1 in ka:
                w1, s1, e1, n1 = roi_bounds[k1]
                for k2 in kb:
                    w2, s2, e2, n2 = roi_bounds[k2]
                    if w1 < e2 and e1 > w2 and s1 < n2 and n1 > s2:
                        geo_ov += 1
            pairs.append(
                {
                    "manifest_a": a,
                    "manifest_b": b,
                    "roi_overlap": roi_ov,
                    "acquisition_overlap": acq_ov,
                    "sha256_overlap": sha_ov,
                    "geo_bbox_overlap": geo_ov,
                }
            )
    return {
        "manifests": {k: str(v) for k, v in manifests.items()},
        "pairs": pairs,
        "all_disjoint": all(
            p["roi_overlap"] == 0
            and p["acquisition_overlap"] == 0
            and p["sha256_overlap"] == 0
            and p["geo_bbox_overlap"] == 0
            for p in pairs
        ),
    }


def unet_layer_summary(base_channels: int = 32) -> dict[str, Any]:
    """Return exact layer channel counts, kernel sizes, groups, and parameter totals."""
    bb = build_backbone("unet", in_channels=6, num_classes=4, base_channels=base_channels)
    layers: list[dict[str, Any]] = []
    total = 0
    for name, m in bb.named_modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            n = sum(p.numel() for p in m.parameters())
            total += n
            layers.append(
                {
                    "name": name,
                    "type": type(m).__name__,
                    "in_channels": m.in_channels,
                    "out_channels": m.out_channels,
                    "kernel_size": list(m.kernel_size),
                    "groups": m.groups,
                    "params": n,
                }
            )
        elif isinstance(m, torch.nn.BatchNorm2d):
            n = sum(p.numel() for p in m.parameters())
            total += n
            layers.append(
                {
                    "name": name,
                    "type": "BatchNorm2d",
                    "num_features": m.num_features,
                    "params": n,
                }
            )
    return {
        "base_channels": base_channels,
        "encoder_channels": [base_channels, base_channels * 2, base_channels * 4],
        "bottleneck_channels": base_channels * 8,
        "total_params": total,
        "layers": layers,
    }


def _apply_hard_penalty(
    logits: np.ndarray,
    prior_map: np.ndarray,
    support_map: np.ndarray,
    penalty: float = 1e4,
    cutoff: float = 0.1,
) -> tuple[np.ndarray, int]:
    """Apply B3 hard geometric mask; returns (pred_mask, penalized_shadow_pixel_count)."""
    pred_b1 = np.argmax(logits, axis=0)
    active = support_map > 0.0
    suppress = active & (prior_map <= cutoff)
    pen_count = int(np.sum((pred_b1 == SHADOW) & suppress))
    adj = logits.copy()
    adj[SHADOW] = np.where(suppress, adj[SHADOW] - penalty, adj[SHADOW])
    return np.argmax(adj, axis=0).astype(np.uint8), pen_count


def roi_cwr_and_recall_bootstrap(
    acc_a: ConfusionAccumulator,
    acc_b: ConfusionAccumulator,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired ROI-cluster bootstrap for CWR (water-bearing ROIs) and shadow recall."""
    common_rois = sorted(set(acc_a.roi_confusions.keys()) & set(acc_b.roi_confusions.keys()))
    water_rois = [
        r
        for r in common_rois
        if int(acc_a.roi_water_confusions[r][CLEAR].sum()) > 0
        and int(acc_b.roi_water_confusions[r][CLEAR].sum()) > 0
    ]

    def _rec(cm: np.ndarray) -> float:
        tp = float(cm[SHADOW, SHADOW])
        den = float(cm[SHADOW, :].sum())
        return tp / den if den > 0 else 0.0

    def _cwr(wm: np.ndarray) -> float | None:
        den = float(wm[CLEAR, :].sum())
        return float(wm[CLEAR, CLEAR] / den) if den > 0 else None

    rec_a_pt = _rec(sum(acc_a.roi_confusions[r] for r in common_rois))
    rec_b_pt = _rec(sum(acc_b.roi_confusions[r] for r in common_rois))
    rng = np.random.default_rng(seed)
    rec_diffs: list[float] = []
    n_r = len(common_rois)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_r, size=n_r)
        cm_a = sum(acc_a.roi_confusions[common_rois[i]] for i in idx)
        cm_b = sum(acc_b.roi_confusions[common_rois[i]] for i in idx)
        rec_diffs.append(_rec(cm_b) - _rec(cm_a))

    cwr_out: dict[str, Any] = {"n_water_rois": len(water_rois), "cwr_b_ci": None, "cwr_diff_ci": None}
    if water_rois:
        wm_a_pt = sum(acc_a.roi_water_confusions[r] for r in water_rois)
        wm_b_pt = sum(acc_b.roi_water_confusions[r] for r in water_rois)
        cwr_a_pt = _cwr(wm_a_pt)
        cwr_b_pt = _cwr(wm_b_pt)
        cwr_b_boots: list[float] = []
        cwr_diff_boots: list[float] = []
        n_w = len(water_rois)
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n_w, size=n_w)
            wma = sum(acc_a.roi_water_confusions[water_rois[i]] for i in idx)
            wmb = sum(acc_b.roi_water_confusions[water_rois[i]] for i in idx)
            ca, cb = _cwr(wma), _cwr(wmb)
            if ca is not None and cb is not None:
                cwr_b_boots.append(cb)
                cwr_diff_boots.append(cb - ca)
        cwr_out = {
            "n_water_rois": len(water_rois),
            "cwr_a_point": cwr_a_pt,
            "cwr_b_point": cwr_b_pt,
            "cwr_b_ci": [float(np.percentile(cwr_b_boots, 2.5)), float(np.percentile(cwr_b_boots, 97.5))],
            "cwr_diff_point": (cwr_b_pt - cwr_a_pt) if (cwr_a_pt is not None and cwr_b_pt is not None) else None,
            "cwr_diff_ci": [float(np.percentile(cwr_diff_boots, 2.5)), float(np.percentile(cwr_diff_boots, 97.5))],
        }

    return {
        "n_rois": n_r,
        "recall_a_point": rec_a_pt,
        "recall_b_point": rec_b_pt,
        "recall_diff_point": rec_b_pt - rec_a_pt,
        "recall_diff_ci": [float(np.percentile(rec_diffs, 2.5)), float(np.percentile(rec_diffs, 97.5))],
        **cwr_out,
    }


def _metrics_brief(acc: ConfusionAccumulator) -> dict[str, Any]:
    m = acc.compute()
    water_rois = sum(
        1 for wm in acc.roi_water_confusions.values() if int(wm[CLEAR].sum()) > 0
    )
    return {
        "shadow_iou": m["shadow_iou"],
        "shadow_precision": m["shadow_precision"],
        "shadow_recall": m["shadow_recall"],
        "miou": m["miou"],
        "shadow_tp": m["shadow_tp"],
        "shadow_fp": m["shadow_fp"],
        "shadow_fn": m["shadow_fn"],
        "clear_water_retention": m["clear_water_retention"],
        "clear_water_lost_to_shadow": m["clear_water_lost_to_shadow"],
        "reference_clear_water": m["reference_clear_water"],
        "water_valid_pixels": m["water_valid_pixels"],
        "water_bearing_rois": water_rois,
        "total_rois": len(acc.roi_confusions),
    }


def evaluate_cohort_controls(
    df: pd.DataFrame,
    ckpt_path: Path,
    val_matched_bias: float,
    cloud_density_thresh: float = 0.1,
    block_size: int = 16,
    shuffle_seeds: tuple[int, ...] = (42, 43, 44),
    penalty: float = 1e4,
) -> dict[str, Any]:
    """Evaluate B1, val-matched B1, B3, Reversed, Block-Shuffled, and Scene-Cloudiness controls."""
    model, pl = load_model_from_checkpoint(ckpt_path, device="cpu")
    ns = pl["norm_stats"]
    mean = ns["mean"]
    std = ns["std"]
    scale = float(ns.get("radiometric_scale", 10000.0))

    accs: dict[str, ConfusionAccumulator] = {
        "B1_unet": ConfusionAccumulator(),
        "B1_val_matched": ConfusionAccumulator(),
        "B3_hard_geometry": ConfusionAccumulator(),
        "B3_wrong_azimuth": ConfusionAccumulator(),
        "B3_scene_cloudiness": ConfusionAccumulator(),
        "sup_only_B1_val_matched": ConfusionAccumulator(),
        "sup_only_B3_hard_geometry": ConfusionAccumulator(),
        "sup_only_B3_wrong_azimuth": ConfusionAccumulator(),
        "sup_only_B3_block_shuffle_s42": ConfusionAccumulator(),
    }
    for ss in shuffle_seeds:
        accs[f"B3_block_shuffle_s{ss}"] = ConfusionAccumulator()

    support_means: list[float] = []
    zero_support_fracs: list[float] = []
    pen_counts: dict[str, int] = {k: 0 for k in ("B3_hard_geometry", "B3_wrong_azimuth", "B3_scene_cloudiness")}
    diff_10_vs_10k = 0
    total_valid_px = 0

    for row in df.itertuples(index=False):
        sample = load_patch(
            row.image_uri,
            row.label_uri,
            patch_id=str(row.patch_id),
            roi_id=str(row.roi_id),
            sun_azimuth=None if pd.isna(row.sun_azimuth) else float(row.sun_azimuth),
            sun_zenith=None if pd.isna(row.sun_zenith) else float(row.sun_zenith),
            sun_angle_valid=bool(row.sun_angle_valid),
        )
        water_mask = None
        w_uri = getattr(row, "water_mask_uri", None)
        if w_uri and not pd.isna(w_uri) and Path(str(w_uri)).exists():
            w_arr, _ = read_geotiff(str(w_uri))
            water_mask = w_arr[0] == 1

        img_n = normalize_bands(
            sample.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=sample.valid_mask
        )
        with torch.no_grad():
            logits = model.backbone(torch.from_numpy(img_n).unsqueeze(0))[0].numpy()
            probs = torch.softmax(torch.from_numpy(logits), dim=0).numpy()

        pred_b1 = np.argmax(logits, axis=0).astype(np.uint8)
        logits_m = logits.copy()
        logits_m[SHADOW] += float(val_matched_bias)
        pred_b1_m = np.argmax(logits_m, axis=0).astype(np.uint8)

        cloud_p = probs[1] + probs[2]
        pr_b3, sup = prior_with_support(
            cloud_p,
            sample.sun_azimuth,
            sample.sun_zenith,
            pixel_m=10.0,
            heights_m=DEFAULT_HEIGHTS_M,
            combine="max",
            valid_mask=sample.valid_mask,
        )
        pr_rev, _ = prior_with_support(
            cloud_p,
            (float(sample.sun_azimuth) + 180.0) % 360.0 if sample.sun_azimuth is not None else None,
            sample.sun_zenith,
            pixel_m=10.0,
            heights_m=DEFAULT_HEIGHTS_M,
            combine="max",
            valid_mask=sample.valid_mask,
        )
        # Constant scene-cloudiness control: replaces directional prior with mean scene cloud probability
        mean_cp = float(np.mean(cloud_p[sample.valid_mask])) if np.any(sample.valid_mask) else 0.0
        pr_const = np.full_like(pr_b3, mean_cp)

        pred_b3, pc_b3 = _apply_hard_penalty(logits, pr_b3, sup, penalty=penalty)
        pred_b3_10, _ = _apply_hard_penalty(logits, pr_b3, sup, penalty=10.0)
        diff_10_vs_10k += int(np.sum(pred_b3[sample.valid_mask] != pred_b3_10[sample.valid_mask]))

        pred_rev, pc_rev = _apply_hard_penalty(logits, pr_rev, sup, penalty=penalty)
        pred_const, pc_const = _apply_hard_penalty(logits, pr_const, sup, penalty=penalty, cutoff=cloud_density_thresh)

        pen_counts["B3_hard_geometry"] += pc_b3
        pen_counts["B3_wrong_azimuth"] += pc_rev
        pen_counts["B3_scene_cloudiness"] += pc_const

        accs["B1_unet"].update(pred_b1, sample.label, roi_id=sample.roi_id, water_mask=water_mask)
        accs["B1_val_matched"].update(pred_b1_m, sample.label, roi_id=sample.roi_id, water_mask=water_mask)
        accs["B3_hard_geometry"].update(pred_b3, sample.label, roi_id=sample.roi_id, water_mask=water_mask)
        accs["B3_wrong_azimuth"].update(pred_rev, sample.label, roi_id=sample.roi_id, water_mask=water_mask)
        accs["B3_scene_cloudiness"].update(pred_const, sample.label, roi_id=sample.roi_id, water_mask=water_mask)

        # Supported-area only (support > 0): isolates direction effect where geometry actually acts
        sup_lbl = np.where(sup > 0.0, sample.label, 255).astype(np.uint8)
        accs["sup_only_B1_val_matched"].update(pred_b1_m, sup_lbl, roi_id=sample.roi_id, water_mask=water_mask)
        accs["sup_only_B3_hard_geometry"].update(pred_b3, sup_lbl, roi_id=sample.roi_id, water_mask=water_mask)
        accs["sup_only_B3_wrong_azimuth"].update(pred_rev, sup_lbl, roi_id=sample.roi_id, water_mask=water_mask)

        for ss in shuffle_seeds:
            sc = block_shuffle_cloud_map(cloud_p, block_size=block_size, seed=ss)
            pr_sh, _ = prior_with_support(
                sc,
                sample.sun_azimuth,
                sample.sun_zenith,
                pixel_m=10.0,
                heights_m=DEFAULT_HEIGHTS_M,
                combine="max",
                valid_mask=sample.valid_mask,
            )
            pred_sh, _ = _apply_hard_penalty(logits, pr_sh, sup, penalty=penalty)
            accs[f"B3_block_shuffle_s{ss}"].update(
                pred_sh, sample.label, roi_id=sample.roi_id, water_mask=water_mask
            )
            if ss == shuffle_seeds[0]:
                accs["sup_only_B3_block_shuffle_s42"].update(
                    pred_sh, sup_lbl, roi_id=sample.roi_id, water_mask=water_mask
                )

        if np.any(sample.valid_mask):
            sv = sup[sample.valid_mask]
            support_means.append(float(np.mean(sv)))
            zero_support_fracs.append(float(np.mean(sv <= 0.0)))
            total_valid_px += int(sv.size)

    # Leave-one-ROI-out shadow IoU delta (B3 - B1_val_matched)
    common_rois = sorted(accs["B3_hard_geometry"].roi_confusions.keys())
    loo_deltas: list[float] = []
    if len(common_rois) >= 2:
        for drop_roi in common_rois:
            c_b3 = sum(accs["B3_hard_geometry"].roi_confusions[r] for r in common_rois if r != drop_roi)
            c_b1 = sum(accs["B1_val_matched"].roi_confusions[r] for r in common_rois if r != drop_roi)
            def _iou(cm: np.ndarray) -> float:
                tp = float(cm[SHADOW, SHADOW])
                den = float(cm[:, SHADOW].sum() + cm[SHADOW, :].sum() - tp)
                return tp / den if den > 0 else 0.0
            loo_deltas.append(_iou(c_b3) - _iou(c_b1))

    # Paired bootstrap on shadow IoU (B3 vs B1_val_matched and B3 vs first block shuffle)
    boot_b3_vs_b1m = paired_roi_bootstrap(
        accs["B1_val_matched"].roi_confusions,
        accs["B3_hard_geometry"].roi_confusions,
        n_bootstrap=500,
        seed=42,
    )
    boot_b3_vs_rev = paired_roi_bootstrap(
        accs["B3_wrong_azimuth"].roi_confusions,
        accs["B3_hard_geometry"].roi_confusions,
        n_bootstrap=500,
        seed=42,
    )
    boot_b3_vs_bsh = paired_roi_bootstrap(
        accs[f"B3_block_shuffle_s{shuffle_seeds[0]}"].roi_confusions,
        accs["B3_hard_geometry"].roi_confusions,
        n_bootstrap=500,
        seed=42,
    )

    return {
        "n_patches": len(df),
        "n_rois": len(common_rois),
        "mean_support": float(np.mean(support_means)) if support_means else 0.0,
        "exact_zero_support_pixel_fraction": float(np.mean(zero_support_fracs)) if zero_support_fracs else 1.0,
        "total_valid_pixels": total_valid_px,
        "diff_pixels_penalty_10_vs_10000": diff_10_vs_10k,
        "penalized_shadow_pixels": pen_counts,
        "metrics": {k: _metrics_brief(v) for k, v in accs.items()},
        "paired_shadow_iou": {
            "b3_vs_b1_val_matched": boot_b3_vs_b1m,
            "b3_vs_wrong_azimuth": boot_b3_vs_rev,
            "b3_vs_block_shuffle": boot_b3_vs_bsh,
        },
        "regional_cwr_and_recall_uncertainty": {
            "b3_vs_b1_val_matched": roi_cwr_and_recall_bootstrap(
                accs["B1_val_matched"], accs["B3_hard_geometry"], n_bootstrap=500, seed=42
            ),
            "b3_vs_block_shuffle": roi_cwr_and_recall_bootstrap(
                accs[f"B3_block_shuffle_s{shuffle_seeds[0]}"], accs["B3_hard_geometry"], n_bootstrap=500, seed=42
            ),
        },
        "loo_b3_minus_b1_matched_range": [float(min(loo_deltas)), float(max(loo_deltas))] if loo_deltas else [],
        "_raw_accs": accs,
    }


def profile_b3_cpu_latency(manifest_path: Path, ckpt_path: Path, n_patches: int = 10) -> dict[str, Any]:
    """Profile B3_hard_geometry CPU latency on the exact same 10 val patches used in cpu_profile.json."""
    df = load_manifest(manifest_path, verify=False)
    val_df = df[df["split"] == "val"].reset_index(drop=True).head(n_patches)
    model, pl = load_model_from_checkpoint(ckpt_path, device="cpu")
    ns = pl["norm_stats"]
    mean, std = ns["mean"], ns["std"]
    scale = float(ns.get("radiometric_scale", 10000.0))

    # Warmup
    s0 = load_patch(val_df.iloc[0]["image_uri"], None, patch_id=str(val_df.iloc[0]["patch_id"]), roi_id=str(val_df.iloc[0]["roi_id"]))
    x0 = torch.from_numpy(normalize_bands(s0.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=s0.valid_mask)).unsqueeze(0)
    with torch.no_grad():
        l0 = model.backbone(x0)[0].numpy()
        p0 = torch.softmax(torch.from_numpy(l0), dim=0).numpy()
        prior_with_support(p0[1] + p0[2], float(val_df.iloc[0]["sun_azimuth"]), float(val_df.iloc[0]["sun_zenith"]), valid_mask=s0.valid_mask)

    times_ms: list[float] = []
    tracemalloc.start()
    for row in val_df.itertuples(index=False):
        s = load_patch(row.image_uri, None, patch_id=str(row.patch_id), roi_id=str(row.roi_id))
        x = torch.from_numpy(normalize_bands(s.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=s.valid_mask)).unsqueeze(0)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model.backbone(x)[0].numpy()
            probs = torch.softmax(torch.from_numpy(logits), dim=0).numpy()
            pr, sup = prior_with_support(probs[1] + probs[2], float(row.sun_azimuth), float(row.sun_zenith), valid_mask=s.valid_mask)
            _apply_hard_penalty(logits, pr, sup, penalty=1e4)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "variant": "B3_hard_geometry",
        "num_params": sum(p.numel() for p in model.backbone.parameters()),
        "additional_trainable_params": 0,
        "n_patches": len(times_ms),
        "patch_shape": [6, 509, 509],
        "mean_ms": float(np.mean(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "peak_py_alloc_mb": float(peak_bytes / (1024 * 1024)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Progress Review diagnostic checks.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/progress_review_diagnostics.json"))
    args = parser.parse_args()

    manifests = {
        "pilot_509": Path("manifests/cloudsen12_l2a_manifest.parquet"),
        "ctx_2000": Path("manifests/cloudsen12_l2a_2000_manifest.parquet"),
        "fresh_25": Path("manifests/cloudsen12_l2a_fresh_holdout_manifest.parquet"),
        "confirm_15": Path("manifests/cloudsen12_l2a_e06_confirm_manifest.parquet"),
    }
    print("1. Cross-manifest overlap audit...", flush=True)
    overlap = cross_manifest_overlap_audit(manifests)

    print("2. UNet layer architecture dump...", flush=True)
    unet_info = unet_layer_summary(base_channels=32)

    print("3. B3 CPU latency profile (10 val patches)...", flush=True)
    w05_dir = Path("artifacts/cloudsen12_runs_w05")
    b3_lat = profile_b3_cpu_latency(manifests["pilot_509"], w05_dir / "w05_baseline_unet_b1_f25_s42/best.pt", n_patches=10)
    print(f"   B3 latency: mean={b3_lat['mean_ms']:.2f} ms, p50={b3_lat['p50_ms']:.2f} ms, p95={b3_lat['p95_ms']:.2f} ms", flush=True)

    # Read frozen val-matched biases from p1_diagnostics.json
    p1 = json.loads(Path("artifacts/cloudsen12_eval/p1_diagnostics.json").read_text(encoding="utf-8"))
    val_biases = {int(r["seed"]): float(r["val"]["matched_bias"]) for r in p1["isolation_results"]}

    pilot_df = load_manifest(manifests["pilot_509"], verify=False)
    fresh_df = load_manifest(manifests["fresh_25"], verify=False)
    confirm_df = load_manifest(manifests["confirm_15"], verify=False)

    splits = {
        "pilot_509_val": pilot_df[pilot_df["split"] == "val"].reset_index(drop=True),
        "pilot_509_test": pilot_df[pilot_df["split"] == "test"].reset_index(drop=True),
        "fresh_25_test": fresh_df[fresh_df["split"] == "test"].reset_index(drop=True),
        "confirm_15_test": confirm_df[confirm_df["split"] == "test"].reset_index(drop=True),
    }

    print("4. Evaluating val-matched B1, B3, reversed, block-shuffle, and scene-cloudiness controls...", flush=True)
    cohort_results: dict[str, dict[str, Any]] = {}
    pooled_3seed: dict[str, Any] = {}
    for split_name, sdf in splits.items():
        cohort_results[split_name] = {}
        seed_accs: list[dict[str, ConfusionAccumulator]] = []
        for seed in (42, 43, 44):
            ckpt = w05_dir / f"w05_baseline_unet_b1_f25_s{seed}/best.pt"
            res = evaluate_cohort_controls(sdf, ckpt, val_matched_bias=val_biases[seed])
            seed_accs.append(res.pop("_raw_accs"))
            cohort_results[split_name][f"s{seed}"] = res
            mb1 = res["metrics"]["B1_val_matched"]
            mb3 = res["metrics"]["B3_hard_geometry"]
            print(
                f"   [{split_name} s{seed}] sup={res['mean_support']:.3f} zero={res['exact_zero_support_pixel_fraction']:.3f} "
                f"diff10v10k={res['diff_pixels_penalty_10_vs_10000']} | "
                f"B1m iou={mb1['shadow_iou']:.4f} rec={mb1['shadow_recall']:.4f} cwr={mb1['clear_water_retention']*100:.2f}% | "
                f"B3 iou={mb3['shadow_iou']:.4f} rec={mb3['shadow_recall']:.4f} cwr={mb3['clear_water_retention']*100:.2f}%",
                flush=True,
            )

        # Shared-seed-set pooled ROI-cluster bootstrap across seeds 42-44
        pooled_accs: dict[str, ConfusionAccumulator] = {}
        for arm_key in ("B1_val_matched", "B3_hard_geometry", "B3_wrong_azimuth", "B3_block_shuffle_s42", "B3_scene_cloudiness"):
            pa = ConfusionAccumulator()
            for r in sorted(seed_accs[0][arm_key].roi_confusions.keys()):
                pa.roi_confusions[r] = sum(sa[arm_key].roi_confusions[r] for sa in seed_accs)
                pa.roi_water_confusions[r] = sum(sa[arm_key].roi_water_confusions[r] for sa in seed_accs)
            pa.global_confusion = sum(pa.roi_confusions.values())
            pa.water_confusion = sum(pa.roi_water_confusions.values())
            pooled_accs[arm_key] = pa

        pooled_3seed[split_name] = {
            "pooled_metrics": {k: _metrics_brief(v) for k, v in pooled_accs.items()},
            "paired_shadow_iou": {
                "b3_vs_b1_val_matched": paired_roi_bootstrap(
                    pooled_accs["B1_val_matched"].roi_confusions,
                    pooled_accs["B3_hard_geometry"].roi_confusions,
                    n_bootstrap=500,
                    seed=42,
                ),
                "b3_vs_block_shuffle": paired_roi_bootstrap(
                    pooled_accs["B3_block_shuffle_s42"].roi_confusions,
                    pooled_accs["B3_hard_geometry"].roi_confusions,
                    n_bootstrap=500,
                    seed=42,
                ),
            },
            "regional_cwr_and_recall_uncertainty": {
                "b3_vs_b1_val_matched": roi_cwr_and_recall_bootstrap(
                    pooled_accs["B1_val_matched"], pooled_accs["B3_hard_geometry"], n_bootstrap=500, seed=42
                ),
                "b3_vs_block_shuffle": roi_cwr_and_recall_bootstrap(
                    pooled_accs["B3_block_shuffle_s42"], pooled_accs["B3_hard_geometry"], n_bootstrap=500, seed=42
                ),
            },
        }

    payload = {
        "provenance": collect_run_provenance(
            manifests["pilot_509"],
            pilot_df,
            transforms=["val_matched_bias", "block_shuffle_16px", "scene_cloudiness_control", "supported_only_subset", "pooled_3seed_shared_roi_bootstrap"],
            seed=42,
            extra={"val_matched_biases": val_biases, "hard_mask_penalty": 10000.0},
        ),
        "cross_manifest_overlap": overlap,
        "unet_architecture": unet_info,
        "b3_cpu_latency": b3_lat,
        "cohort_controls": cohort_results,
        "pooled_3seed_shared_roi": pooled_3seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
