"""Execute P1 Audit Experiments (ShadowSense_AI_Build_Audit.pdf p.5):
1. Fallback exact-identity & binned-support recall verification
2. Isolate B3 geometry vs recall-matched B1 threshold & B3_wrong_azimuth / B3_shuffled_cloud
3. Diagnose trained B4 internals (delta magnitude, flips, prior-removed ablation, E06 overlap)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from shadowsense.data.loader import CLEAR, IGNORE, SHADOW, load_patch, normalize_bands, read_geotiff
from shadowsense.data.registry import collect_run_provenance, compute_file_sha256, load_manifest
from shadowsense.evaluation.bootstrap import paired_roi_bootstrap
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.geometry.projection import prior_batch, shuffle_cloud_map
from shadowsense.inference import load_model_from_checkpoint
from shadowsense.models.losses import MaskedSegmentationLoss


def _apply_b1_bias(logits: torch.Tensor, bias: float) -> np.ndarray:
    adj = logits.clone()
    adj[:, SHADOW] = adj[:, SHADOW] + float(bias)
    return torch.argmax(adj, dim=1).cpu().numpy().astype(np.uint8)


def _find_recall_matched_bias(
    logits_list: list[tuple[torch.Tensor, np.ndarray, np.ndarray]],
    target_recall: float,
) -> float:
    """Grid + bisection search over additive shadow-logit bias to match validation recall."""
    lo, hi = -8.0, 4.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        tp = 0
        fn = 0
        for lg, tgt, vm in logits_list:
            pred = _apply_b1_bias(lg, mid)[0]
            valid = vm & (tgt != IGNORE)
            tp += int(np.sum((pred == SHADOW) & (tgt == SHADOW) & valid))
            fn += int(np.sum((pred != SHADOW) & (tgt == SHADOW) & valid))
        rec = tp / max(1, tp + fn)
        if rec < target_recall:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_p1_suite(
    manifest_path: Path,
    runs_dir: Path,
    seeds: tuple[int, ...] = (42, 43, 44),
    fraction_tag: str = "f25",
    prefix: str = "w05_",
) -> dict[str, Any]:
    df = load_manifest(manifest_path, verify=True)

    def _load_split_samples(split_name: str) -> list[dict[str, Any]]:
        sub = df[df["split"] == split_name].reset_index(drop=True)
        out = []
        for row in sub.itertuples(index=False):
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
            out.append({"sample": s, "water_mask": w_mask})
        return out

    val_items = _load_split_samples("val")
    test_items = _load_split_samples("test")

    fallback_checks: list[dict[str, Any]] = []
    isolation_results: list[dict[str, Any]] = []
    b4_diagnostics: list[dict[str, Any]] = []

    for seed in seeds:
        b1_ckpt = runs_dir / f"{prefix}baseline_unet_b1_{fraction_tag}_s{seed}" / "best.pt"
        b3_ckpt = runs_dir / f"{prefix}hard_geometry_b3_{fraction_tag}_s{seed}" / "best.pt"
        b4_ckpt = runs_dir / f"{prefix}hybrid_soft_residual_b4_{fraction_tag}_s{seed}" / "best.pt"

        b1_model, b1_payload = load_model_from_checkpoint(b1_ckpt, device="cpu")
        b3_model, _ = load_model_from_checkpoint(b3_ckpt, device="cpu")
        b4_model, _ = load_model_from_checkpoint(b4_ckpt, device="cpu")

        norm = b1_payload.get("norm_stats", {})
        mean = norm.get("mean")
        std = norm.get("std")
        scale = float(norm.get("radiometric_scale", 10000.0))

        # --- 1. Fallback exact-identity check (missing angles + cropped source/support==0) ---
        max_diff_b3_missing = 0.0
        max_diff_b4_missing = 0.0
        max_diff_b3_zero_sup = 0.0
        max_diff_b4_zero_sup = 0.0
        with torch.no_grad():
            for item in test_items[:5]:
                s = item["sample"]
                img_np = normalize_bands(s.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=s.valid_mask)
                img_t = torch.from_numpy(img_np).unsqueeze(0)
                vm = s.valid_mask[np.newaxis, :, :]
                lg_b1 = b1_model(img_t)["logits"]
                lg_b3_na = b3_model(img_t, sun_azimuth=[None], sun_zenith=[None], valid_masks=vm)["logits"]
                lg_b4_na = b4_model(img_t, sun_azimuth=[None], sun_zenith=[None], valid_masks=vm)["logits"]
                max_diff_b3_missing = max(max_diff_b3_missing, float(torch.max(torch.abs(lg_b1 - lg_b3_na)).item()))
                max_diff_b4_missing = max(max_diff_b4_missing, float(torch.max(torch.abs(lg_b1 - lg_b4_na)).item()))

                out_b3_v = b3_model(img_t, sun_azimuth=[s.sun_azimuth], sun_zenith=[s.sun_zenith], valid_masks=vm)
                out_b4_v = b4_model(img_t, sun_azimuth=[s.sun_azimuth], sun_zenith=[s.sun_zenith], valid_masks=vm)
                sup_zero = out_b4_v["support"][0, 0] <= 0.0
                if torch.any(sup_zero):
                    max_diff_b3_zero_sup = max(
                        max_diff_b3_zero_sup,
                        float(torch.max(torch.abs(lg_b1[0, 3][sup_zero] - out_b3_v["logits"][0, 3][sup_zero])).item()),
                    )
                    max_diff_b4_zero_sup = max(
                        max_diff_b4_zero_sup,
                        float(torch.max(torch.abs(lg_b1[0, 3][sup_zero] - out_b4_v["logits"][0, 3][sup_zero])).item()),
                    )

        fallback_checks.append(
            {
                "seed": seed,
                "max_abs_diff_b3_missing_angles": max_diff_b3_missing,
                "max_abs_diff_b4_missing_angles": max_diff_b4_missing,
                "max_abs_diff_b3_zero_support": max_diff_b3_zero_sup,
                "max_abs_diff_b4_zero_support": max_diff_b4_zero_sup,
                "exact_identity_verified": max(
                    max_diff_b3_missing, max_diff_b4_missing, max_diff_b3_zero_sup, max_diff_b4_zero_sup
                ) == 0.0,
            }
        )

        # --- Cache B1 logits and evaluate B3 vs matched threshold & negative controls ---
        def _eval_isolation_split(split_name: str, items: list[dict[str, Any]], bias_val: float | None = None) -> tuple[dict[str, Any], float]:
            cached_logits: list[tuple[torch.Tensor, np.ndarray, np.ndarray]] = []
            acc_b1 = ConfusionAccumulator()
            acc_b3 = ConfusionAccumulator()
            acc_b3_wrong = ConfusionAccumulator()
            acc_b3_shuf = ConfusionAccumulator()

            bins = [(0.0, 0.0, "sup=0"), (0.0, 0.25, "0<sup<=0.25"), (0.25, 0.5, "0.25<sup<=0.5"), (0.5, 1.0, "sup>0.5")]
            bin_stats = {b[2]: {"valid_shadow_ref": 0, "b1_tp": 0, "b3_tp": 0, "b4_tp": 0, "pixels": 0} for b in bins}
            prior_overlap_tp = prior_overlap_fp = prior_overlap_fn = 0

            with torch.no_grad():
                for it in items:
                    s = it["sample"]
                    wm = it["water_mask"]
                    img_np = normalize_bands(s.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=s.valid_mask)
                    img_t = torch.from_numpy(img_np).unsqueeze(0)
                    vm_batch = s.valid_mask[np.newaxis, :, :]
                    lg = b1_model(img_t)["logits"]
                    cached_logits.append((lg, s.label, s.valid_mask))

                    p_b1 = torch.argmax(lg[0], dim=0).numpy().astype(np.uint8)
                    out_b3 = b3_model(img_t, sun_azimuth=[s.sun_azimuth], sun_zenith=[s.sun_zenith], valid_masks=vm_batch)
                    p_b3 = torch.argmax(out_b3["logits"][0], dim=0).numpy().astype(np.uint8)

                    # Hard filter with 180-deg reversed azimuth
                    cloud_np = b3_model.compute_cloud_prob(lg).numpy()
                    az_rev = [(float(s.sun_azimuth) + 180.0) % 360.0] if s.sun_azimuth is not None else [None]
                    p_rev, s_rev, av_rev = prior_batch(cloud_np, az_rev, [s.sun_zenith], pixel_m=b3_model.pixel_m, heights_m=b3_model.heights_m, valid_masks=vm_batch, return_support=True)
                    lg_wrong = lg[0].numpy().copy()
                    act_w = (av_rev[0, 0] > 0.5) & (s_rev[0, 0] > 0.0)
                    lg_wrong[SHADOW] -= (1.0 - (p_rev[0, 0] > 0.1).astype(np.float32)) * act_w.astype(np.float32) * 1e4
                    p_b3_wrong = np.argmax(lg_wrong, axis=0).astype(np.uint8)

                    # Hard filter with shuffled cloud map
                    cloud_shuf = shuffle_cloud_map(cloud_np[0], seed=seed)[np.newaxis, :, :]
                    p_sh, s_sh, av_sh = prior_batch(cloud_shuf, [s.sun_azimuth], [s.sun_zenith], pixel_m=b3_model.pixel_m, heights_m=b3_model.heights_m, valid_masks=vm_batch, return_support=True)
                    lg_shuf = lg[0].numpy().copy()
                    act_s = (av_sh[0, 0] > 0.5) & (s_sh[0, 0] > 0.0)
                    lg_shuf[SHADOW] -= (1.0 - (p_sh[0, 0] > 0.1).astype(np.float32)) * act_s.astype(np.float32) * 1e4
                    p_b3_shuf = np.argmax(lg_shuf, axis=0).astype(np.uint8)

                    acc_b1.update(p_b1, s.label, roi_id=s.roi_id, water_mask=wm)
                    acc_b3.update(p_b3, s.label, roi_id=s.roi_id, water_mask=wm)
                    acc_b3_wrong.update(p_b3_wrong, s.label, roi_id=s.roi_id, water_mask=wm)
                    acc_b3_shuf.update(p_b3_shuf, s.label, roi_id=s.roi_id, water_mask=wm)

                    # Support-bin recall & geometric overlap with true shadows
                    sup_map = out_b3["support"][0, 0].numpy()
                    prior_map = out_b3["prior"][0, 0].numpy()
                    out_b4 = b4_model(img_t, sun_azimuth=[s.sun_azimuth], sun_zenith=[s.sun_zenith], valid_masks=vm_batch)
                    p_b4 = torch.argmax(out_b4["logits"][0], dim=0).numpy().astype(np.uint8)

                    valid_ref = s.valid_mask & (s.label != IGNORE)
                    prior_mask = (prior_map > 0.1) & valid_ref
                    true_shad = (s.label == SHADOW) & valid_ref
                    prior_overlap_tp += int(np.sum(prior_mask & true_shad))
                    prior_overlap_fp += int(np.sum(prior_mask & (~true_shad)))
                    prior_overlap_fn += int(np.sum((~prior_mask) & true_shad))

                    for lo_s, hi_s, b_name in bins:
                        if lo_s == 0.0 and hi_s == 0.0:
                            bm = valid_ref & (sup_map <= 0.0)
                        else:
                            bm = valid_ref & (sup_map > lo_s) & (sup_map <= hi_s)
                        bin_stats[b_name]["pixels"] += int(np.sum(bm))
                        shad_m = bm & (s.label == SHADOW)
                        bin_stats[b_name]["valid_shadow_ref"] += int(np.sum(shad_m))
                        bin_stats[b_name]["b1_tp"] += int(np.sum(shad_m & (p_b1 == SHADOW)))
                        bin_stats[b_name]["b3_tp"] += int(np.sum(shad_m & (p_b3 == SHADOW)))
                        bin_stats[b_name]["b4_tp"] += int(np.sum(shad_m & (p_b4 == SHADOW)))

            m_b3 = acc_b3.compute()
            if bias_val is None:
                bias_use = _find_recall_matched_bias(cached_logits, float(m_b3["shadow_recall"]))
            else:
                bias_use = bias_val

            acc_b1_matched = ConfusionAccumulator()
            for it, (lg, _, _) in zip(items, cached_logits):
                p_match = _apply_b1_bias(lg, bias_use)[0]
                acc_b1_matched.update(p_match, it["sample"].label, roi_id=it["sample"].roi_id, water_mask=it["water_mask"])

            for b_name, st in bin_stats.items():
                denom = max(1, st["valid_shadow_ref"])
                st["b1_recall"] = st["b1_tp"] / denom if st["valid_shadow_ref"] > 0 else None
                st["b3_recall"] = st["b3_tp"] / denom if st["valid_shadow_ref"] > 0 else None
                st["b4_recall"] = st["b4_tp"] / denom if st["valid_shadow_ref"] > 0 else None

            res = {
                "split": split_name,
                "matched_bias": bias_use,
                "B1_unet": {k: v for k, v in acc_b1.compute().items() if k != "confusion_matrices"},
                "B1_recall_matched_threshold": acc_b1_matched.compute(),
                "B3_hard_geometry": m_b3,
                "B3_wrong_azimuth": acc_b3_wrong.compute(),
                "B3_shuffled_cloud": acc_b3_shuf.compute(),
                "paired_b3_vs_matched_thresh": paired_roi_bootstrap(acc_b1_matched.roi_confusions, acc_b3.roi_confusions, n_bootstrap=500, seed=seed),
                "paired_b3_vs_wrong_az": paired_roi_bootstrap(acc_b3_wrong.roi_confusions, acc_b3.roi_confusions, n_bootstrap=500, seed=seed),
                "paired_b3_vs_shuffled": paired_roi_bootstrap(acc_b3_shuf.roi_confusions, acc_b3.roi_confusions, n_bootstrap=500, seed=seed),
                "support_bin_recall": bin_stats,
                "prior_gt_shadow_overlap_iou": prior_overlap_tp / max(1, prior_overlap_tp + prior_overlap_fp + prior_overlap_fn),
                "prior_gt_shadow_recall": prior_overlap_tp / max(1, prior_overlap_tp + prior_overlap_fn),
            }
            return res, bias_use

        val_iso, matched_bias = _eval_isolation_split("val", val_items, bias_val=None)
        test_iso, _ = _eval_isolation_split("test", test_items, bias_val=matched_bias)
        isolation_results.append({"seed": seed, "val": val_iso, "test": test_iso})

        # --- 3. Diagnose trained B4 internals (active fraction, correction magnitude, flips, prior-removed ablation) ---
        b4_model.eval()
        assert b4_model.fusion is not None
        acc_b4_intact = ConfusionAccumulator()
        acc_b4_noprior = ConfusionAccumulator()
        active_px = 0
        total_px = 0
        flips_vs_b1 = 0
        flips_noprior_vs_intact = 0
        delta_abs_sum = 0.0
        delta_max = 0.0
        prior_vals_sum = 0.0

        with torch.no_grad():
            for it in test_items:
                s = it["sample"]
                img_np = normalize_bands(s.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=s.valid_mask)
                img_t = torch.from_numpy(img_np).unsqueeze(0)
                vm_batch = s.valid_mask[np.newaxis, :, :]
                out = b4_model(img_t, sun_azimuth=[s.sun_azimuth], sun_zenith=[s.sun_zenith], valid_masks=vm_batch)
                lg_base = out["baseline_logits"]
                lg_intact = out["logits"]
                zero_prior = torch.zeros_like(out["prior"])
                nir = img_t[:, b4_model.nir_band_idx : b4_model.nir_band_idx + 1]
                lg_noprior = b4_model.fusion(lg_base, zero_prior, nir, out["available"], support=out["support"])

                p_b1 = torch.argmax(lg_base[0], dim=0).numpy().astype(np.uint8)
                p_int = torch.argmax(lg_intact[0], dim=0).numpy().astype(np.uint8)
                p_nop = torch.argmax(lg_noprior[0], dim=0).numpy().astype(np.uint8)

                acc_b4_intact.update(p_int, s.label, roi_id=s.roi_id, water_mask=it["water_mask"])
                acc_b4_noprior.update(p_nop, s.label, roi_id=s.roi_id, water_mask=it["water_mask"])

                act = (out["available"][0, 0].numpy() > 0.5) & (out["support"][0, 0].numpy() > 0.0) & s.valid_mask
                delta_arr = (lg_intact[0, SHADOW] - lg_base[0, SHADOW]).numpy()
                active_px += int(np.sum(act))
                total_px += int(np.sum(s.valid_mask))
                delta_abs_sum += float(np.sum(np.abs(delta_arr[act]))) if np.any(act) else 0.0
                if np.any(act):
                    delta_max = max(delta_max, float(np.max(np.abs(delta_arr[act]))))
                prior_vals_sum += float(np.sum(out["prior"][0, 0].numpy()[act])) if np.any(act) else 0.0
                flips_vs_b1 += int(np.sum((p_int != p_b1) & s.valid_mask))
                flips_noprior_vs_intact += int(np.sum((p_nop != p_int) & s.valid_mask))

        # Check fusion gradient magnitude on test batch sample 0
        s0 = test_items[0]["sample"]
        img0 = torch.from_numpy(normalize_bands(s0.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=s0.valid_mask)).unsqueeze(0)
        out0 = b4_model(img0, sun_azimuth=[s0.sun_azimuth], sun_zenith=[s0.sun_zenith], valid_masks=s0.valid_mask[np.newaxis, :, :])
        loss0 = MaskedSegmentationLoss(ignore_index=IGNORE, dice_weight=0.5)(out0["logits"], torch.from_numpy(s0.label).unsqueeze(0).long())
        loss0.backward()
        grad_norm = float(
            np.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in b4_model.fusion.parameters() if p.grad is not None))
        )
        b4_model.zero_grad()

        b4_diagnostics.append(
            {
                "seed": seed,
                "checkpoint_sha256": compute_file_sha256(b4_ckpt),
                "active_pixel_fraction": active_px / max(1, total_px),
                "mean_prior_on_active": prior_vals_sum / max(1, active_px),
                "mean_abs_delta_logit_on_active": delta_abs_sum / max(1, active_px),
                "max_abs_delta_logit": delta_max,
                "flipped_pred_fraction_vs_b1": flips_vs_b1 / max(1, total_px),
                "flipped_pred_fraction_noprior_vs_intact": flips_noprior_vs_intact / max(1, total_px),
                "fusion_grad_l2_norm": grad_norm,
                "b4_intact_test": acc_b4_intact.compute(),
                "b4_prior_removed_test": acc_b4_noprior.compute(),
            }
        )

    # --- 4. Deliberately cropped source-cloud fallback experiment (Audit P1, p.5) ---
    # Compare intact 509x509 context vs central 256x256 and 128x128 crops on the identical central 128x128 target core
    cropped_source_cloud_checks: list[dict[str, Any]] = []
    b1_s42, p_s42 = load_model_from_checkpoint(runs_dir / f"{prefix}baseline_unet_b1_{fraction_tag}_s{seeds[0]}" / "best.pt", device="cpu")
    b3_s42, _ = load_model_from_checkpoint(runs_dir / f"{prefix}hard_geometry_b3_{fraction_tag}_s{seeds[0]}" / "best.pt", device="cpu")
    b4_s42, _ = load_model_from_checkpoint(runs_dir / f"{prefix}hybrid_soft_residual_b4_{fraction_tag}_s{seeds[0]}" / "best.pt", device="cpu")
    norm42 = p_s42.get("norm_stats", {})
    m42, st42, sc42 = norm42.get("mean"), norm42.get("std"), float(norm42.get("radiometric_scale", 10000.0))

    cloud_shadow_items = [
        it for it in test_items if int(np.sum(it["sample"].label == SHADOW)) > 2000
    ][:10]
    with torch.no_grad():
        for ctx_size in (509, 256, 128):
            acc_cb1 = ConfusionAccumulator()
            acc_cb3 = ConfusionAccumulator()
            acc_cb4 = ConfusionAccumulator()
            sup_vals: list[float] = []
            zero_sup_fracs: list[float] = []
            max_zero_sup_diff = 0.0
            for it in cloud_shadow_items:
                s = it["sample"]
                H, W = s.label.shape
                r0_c, c0_c = (H - ctx_size) // 2, (W - ctx_size) // 2
                r1_c, c1_c = r0_c + ctx_size, c0_c + ctx_size
                core = 128
                off = (ctx_size - core) // 2
                t_sl = (slice(r0_c + off, r0_c + off + core), slice(c0_c + off, c0_c + off + core))
                c_sl = (slice(off, off + core), slice(off, off + core))

                img_crop = normalize_bands(s.image[:, r0_c:r1_c, c0_c:c1_c], mean=m42, std=st42, radiometric_scale=sc42, valid_mask=s.valid_mask[r0_c:r1_c, c0_c:c1_c])
                vm_crop = s.valid_mask[r0_c:r1_c, c0_c:c1_c][np.newaxis, :, :]
                img_t = torch.from_numpy(img_crop).unsqueeze(0)
                o1 = b1_s42(img_t)["logits"]
                o3 = b3_s42(img_t, sun_azimuth=[s.sun_azimuth], sun_zenith=[s.sun_zenith], valid_masks=vm_crop)
                o4 = b4_s42(img_t, sun_azimuth=[s.sun_azimuth], sun_zenith=[s.sun_zenith], valid_masks=vm_crop)

                p1_core = torch.argmax(o1[0, :, c_sl[0], c_sl[1]], dim=0).numpy().astype(np.uint8)
                p3_core = torch.argmax(o3["logits"][0, :, c_sl[0], c_sl[1]], dim=0).numpy().astype(np.uint8)
                p4_core = torch.argmax(o4["logits"][0, :, c_sl[0], c_sl[1]], dim=0).numpy().astype(np.uint8)
                lbl_core = s.label[t_sl[0], t_sl[1]]
                wm_core = it["water_mask"][t_sl[0], t_sl[1]] if it["water_mask"] is not None else None
                acc_cb1.update(p1_core, lbl_core, roi_id=s.roi_id, water_mask=wm_core)
                acc_cb3.update(p3_core, lbl_core, roi_id=s.roi_id, water_mask=wm_core)
                acc_cb4.update(p4_core, lbl_core, roi_id=s.roi_id, water_mask=wm_core)

                sup_core = o4["support"][0, 0, c_sl[0], c_sl[1]]
                sup_vals.append(float(sup_core.mean().item()))
                zmask = sup_core <= 0.0
                zero_sup_fracs.append(float(zmask.float().mean().item()))
                if torch.any(zmask):
                    d3 = torch.max(torch.abs(o1[0, 3, c_sl[0], c_sl[1]][zmask] - o3["logits"][0, 3, c_sl[0], c_sl[1]][zmask])).item()
                    d4 = torch.max(torch.abs(o1[0, 3, c_sl[0], c_sl[1]][zmask] - o4["logits"][0, 3, c_sl[0], c_sl[1]][zmask])).item()
                    max_zero_sup_diff = max(max_zero_sup_diff, float(d3), float(d4))

            cropped_source_cloud_checks.append(
                {
                    "source_size": ctx_size,
                    "target_core_size": 128,
                    "n_patches": len(cloud_shadow_items),
                    "mean_support": float(np.mean(sup_vals)) if sup_vals else 0.0,
                    "mean_zero_support_fraction": float(np.mean(zero_sup_fracs)) if zero_sup_fracs else 0.0,
                    "max_abs_diff_zero_support": max_zero_sup_diff,
                    "B1_unet": {k: v for k, v in acc_cb1.compute().items() if k != "confusion_matrices"},
                    "B3_hard_geometry": {k: v for k, v in acc_cb3.compute().items() if k != "confusion_matrices"},
                    "B4_soft_residual": {k: v for k, v in acc_cb4.compute().items() if k != "confusion_matrices"},
                }
            )

    return {
        "provenance": collect_run_provenance(manifest_path, df, transforms=norm42, seed=seeds[0]),
        "fallback_checks": fallback_checks,
        "isolation_results": isolation_results,
        "b4_diagnostics": b4_diagnostics,
        "cropped_source_cloud_checks": cropped_source_cloud_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P1 diagnostic and geometry isolation experiments.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/cloudsen12_l2a_manifest.parquet"))
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/cloudsen12_runs_w05"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/p1_diagnostics.json"))
    args = parser.parse_args()

    payload = run_p1_suite(args.manifest, args.runs_dir, seeds=tuple(args.seeds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
