"""Synthetic source-availability benchmark (Review p.7) and OOF 256/509/2000 context study (Review p.9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    from scripts.train import PatchDataset, seed_everything
except ModuleNotFoundError:
    from train import PatchDataset, seed_everything
from shadowsense.data.loader import IGNORE, compute_channel_stats, load_patch, normalize_bands, read_geotiff
from shadowsense.data.registry import load_manifest
from shadowsense.evaluation.bootstrap import paired_roi_bootstrap
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.geometry.projection import (
    DEFAULT_HEIGHTS_M,
    block_shuffle_cloud_map,
    compute_displacement_pixels,
    prior_with_support,
    shift,
    shuffle_cloud_map,
)
from shadowsense.inference import load_model_from_checkpoint
from shadowsense.models.fusion import ShadowFusion, ShadowSenseModel
from shadowsense.models.losses import MaskedSegmentationLoss, compute_class_weights
from shadowsense.models.unet import build_backbone


def run_synthetic_source_availability() -> dict[str, Any]:
    """Reproduce Review p.7 table: central 256x256 support vs source window (256, 509, 2000) & memory check."""
    zeniths = [30.0, 45.0, 60.0]
    windows = [256, 509, 2000]
    target_size = 256
    rows: list[dict[str, Any]] = []

    for zen in zeniths:
        row: dict[str, Any] = {"solar_zenith_deg": zen}
        for win in windows:
            ones = np.ones((win, win), dtype=np.float32)
            _, sup = prior_with_support(
                ones,
                az_deg=0.0,
                zen_deg=zen,
                pixel_m=10.0,
                heights_m=DEFAULT_HEIGHTS_M,
                combine="max",
            )
            r0 = (win - target_size) // 2
            c0 = (win - target_size) // 2
            center_sup = sup[r0 : r0 + target_size, c0 : c0 + target_size]
            row[f"support_{win}px_pct"] = round(float(center_sup.mean() * 100.0), 2)
        row["gain_2000_over_509_pts"] = round(row["support_2000px_pct"] - row["support_509px_pct"], 2)
        rows.append(row)

    # Bounded-memory check at 2000x2000: streaming prior_with_support vs naive 16-map stack
    rng = np.random.default_rng(42)
    cloud_2k = rng.random((2000, 2000), dtype=np.float32)

    tracemalloc.start()
    t0 = time.perf_counter()
    p_stream, _ = prior_with_support(cloud_2k, az_deg=35.0, zen_deg=55.0, pixel_m=10.0, heights_m=DEFAULT_HEIGHTS_M)
    stream_ms = (time.perf_counter() - t0) * 1000.0
    _, stream_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    maps = []
    for h in DEFAULT_HEIGHTS_M:
        dr, dc = compute_displacement_pixels(35.0, 55.0, h, pixel_m=10.0)
        maps.append(shift(cloud_2k, dr, dc))
    p_stack = np.maximum.reduce(maps).astype(np.float32)
    stack_ms = (time.perf_counter() - t0) * 1000.0
    _, stack_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    max_abs_diff = float(np.max(np.abs(p_stream - p_stack)))
    return {
        "source_availability_table": rows,
        "memory_benchmark_2000x2000": {
            "streaming_ms": round(stream_ms, 2),
            "streaming_peak_mib": round(stream_peak_bytes / (1024.0 * 1024.0), 2),
            "stacked_ms": round(stack_ms, 2),
            "stacked_peak_mib": round(stack_peak_bytes / (1024.0 * 1024.0), 2),
            "max_abs_diff": max_abs_diff,
        },
    }


def _crop_around(arr: np.ndarray, cy: int, cx: int, size: int) -> np.ndarray:
    half = size // 2
    r0 = cy - half
    c0 = cx - half
    return arr[..., r0 : r0 + size, c0 : c0 + size]


def _build_oof_backbone_models(
    train_df: pd.DataFrame,
    base_cfg: dict[str, Any],
    oof_folds: int,
    seed: int,
) -> tuple[dict[str, tuple[torch.nn.Module, np.ndarray, np.ndarray]], list[list[str]]]:
    """Train K ROI-grouped out-of-fold B1 backbones so residual training never uses in-sample logits."""
    rois = sorted(train_df["roi_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    perm_rois = list(rng.permutation(rois))
    folds = [set(perm_rois[i::oof_folds]) for i in range(oof_folds)]
    fold_lists = [sorted(f) for f in folds]

    scale = float(base_cfg.get("radiometric_scale", 10000.0))
    crop_size = int(base_cfg.get("crop_size", 256))
    crops_per_patch = int(base_cfg.get("crops_per_patch", 4))
    epochs = min(int(base_cfg.get("epochs", 12)), 12)
    lr = float(base_cfg.get("lr", 5e-4))
    dice_w = float(base_cfg.get("dice_weight", 0.5))
    use_cw = bool(base_cfg.get("use_class_weights", True))

    patch_to_model: dict[str, tuple[torch.nn.Module, np.ndarray, np.ndarray]] = {}
    for f_idx, val_rois in enumerate(folds):
        f_train_df = train_df[~train_df["roi_id"].astype(str).isin(val_rois)].reset_index(drop=True)
        f_oof_df = train_df[train_df["roi_id"].astype(str).isin(val_rois)].reset_index(drop=True)
        if f_train_df.empty or f_oof_df.empty:
            continue

        seed_everything(seed + f_idx + 1)
        f_samples = [
            load_patch(r.image_uri, r.label_uri, patch_id=str(r.patch_id), roi_id=str(r.roi_id))
            for r in f_train_df.itertuples(index=False)
        ]
        mean, std = compute_channel_stats(f_samples, radiometric_scale=scale)
        ds = PatchDataset(
            f_train_df,
            mean=mean,
            std=std,
            radiometric_scale=scale,
            crop_size=crop_size,
            augment=True,
            seed=seed + f_idx + 1,
            crops_per_patch=crops_per_patch,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
        backbone = build_backbone(
            name=str(base_cfg.get("backbone", "unet")),
            in_channels=6,
            num_classes=4,
            base_channels=int(base_cfg.get("base_channels", 32)),
        )
        cw = compute_class_weights([s.label for s in f_samples if s.label is not None]) if use_cw else None
        criterion = MaskedSegmentationLoss(ignore_index=IGNORE, class_weights=cw, dice_weight=dice_w)
        opt = torch.optim.AdamW(backbone.parameters(), lr=lr, weight_decay=1e-4)

        print(f"[OOF fold {f_idx+1}/{oof_folds}] training on {len(f_train_df)} ROIs for {epochs} epochs...", flush=True)
        backbone.train()
        for ep in range(1, epochs + 1):
            tot = 0.0
            for batch in loader:
                opt.zero_grad()
                loss = criterion(backbone(batch["image"]), batch["label"])
                loss.backward()
                opt.step()
                tot += float(loss.item())
            if ep == 1 or ep == epochs:
                print(f"  [OOF fold {f_idx+1}] epoch {ep}/{epochs} loss={tot/max(1,len(loader)):.4f}", flush=True)
        backbone.eval()

        for r in f_oof_df.itertuples(index=False):
            patch_to_model[str(r.patch_id)] = (backbone, mean, std)
    return patch_to_model, fold_lists


def run_real_context_study(
    manifest_path: Path,
    baseline_checkpoint: Path,
    target_size: int = 256,
    source_sizes: tuple[int, ...] = (256, 509, 2000),
    epochs: int = 15,
    lr: float = 5e-4,
    seed: int = 42,
    eval_split: str = "val",
    oof_folds: int = 3,
    use_class_weights: bool = True,
    dice_weight: float = 0.5,
    multi_interior_train_tiles: bool = True,
) -> dict[str, Any]:
    """Hold target & baseline B1 logits fixed while varying source context width (256, 509, 2000)."""
    seed_everything(seed)
    df = load_manifest(manifest_path, verify=True)
    model, payload = load_model_from_checkpoint(baseline_checkpoint, device="cpu")
    base_cfg = payload.get("config", {})
    norm_stats = payload.get("norm_stats", {})
    mean = np.asarray(norm_stats.get("mean"), dtype=np.float32)
    std = np.asarray(norm_stats.get("std"), dtype=np.float32)
    scale = float(norm_stats.get("radiometric_scale", 10000.0))

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    oof_models: dict[str, tuple[torch.nn.Module, np.ndarray, np.ndarray]] = {}
    oof_fold_lists: list[list[str]] = []
    if oof_folds > 1 and train_df["roi_id"].nunique() >= oof_folds:
        oof_models, oof_fold_lists = _build_oof_backbone_models(
            train_df, base_cfg=base_cfg, oof_folds=oof_folds, seed=seed
        )

    def _prepare_split(split_name: str, is_train: bool) -> list[dict[str, Any]]:
        sub = df[df["split"] == split_name].reset_index(drop=True)
        items: list[dict[str, Any]] = []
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

                if is_train and sample.patch_id in oof_models:
                    b_net, b_mean, b_std = oof_models[sample.patch_id]
                else:
                    b_net, b_mean, b_std = model.backbone, mean, std

                norm_img = normalize_bands(
                    sample.image, mean=b_mean, std=b_std, radiometric_scale=scale, valid_mask=sample.valid_mask
                )
                img_t = torch.from_numpy(norm_img).unsqueeze(0)
                logits_full = b_net(img_t)[0]  # (4, H, W)
                probs_full = torch.softmax(logits_full, dim=0)
                cloud_full = (probs_full[1] + probs_full[2]).numpy().astype(np.float32)

                water_full = None
                if hasattr(row, "water_mask_uri") and row.water_mask_uri and not pd.isna(row.water_mask_uri):
                    w_arr, _ = read_geotiff(row.water_mask_uri)
                    water_full = w_arr[0] == 1

                H, W = sample.label.shape
                if is_train and multi_interior_train_tiles and H >= 2000 and W >= 2000:
                    centers = [(1000, 1000), (620, 620), (620, 1380), (1380, 620), (1380, 1380)]
                else:
                    centers = [(H // 2, W // 2)]

                # Compute priors once over full scene for the largest context, and per-tile for cropped contexts
                full_prior_2k = None
                if sample.sun_angle_valid and sample.sun_azimuth is not None and sample.sun_zenith is not None and 2000 in source_sizes and H >= 2000:
                    p2k, s2k = prior_with_support(
                        cloud_full,
                        az_deg=sample.sun_azimuth,
                        zen_deg=sample.sun_zenith,
                        pixel_m=model.pixel_m,
                        heights_m=model.heights_m,
                        valid_mask=sample.valid_mask,
                    )
                    pw2k, _ = prior_with_support(
                        cloud_full,
                        az_deg=(sample.sun_azimuth + 180.0) % 360.0,
                        zen_deg=sample.sun_zenith,
                        pixel_m=model.pixel_m,
                        heights_m=model.heights_m,
                        valid_mask=sample.valid_mask,
                    )
                    ps2k, _ = prior_with_support(
                        shuffle_cloud_map(cloud_full, seed=seed),
                        az_deg=sample.sun_azimuth,
                        zen_deg=sample.sun_zenith,
                        pixel_m=model.pixel_m,
                        heights_m=model.heights_m,
                        valid_mask=sample.valid_mask,
                    )
                    pbs2k, _ = prior_with_support(
                        block_shuffle_cloud_map(cloud_full, block_size=16, seed=seed),
                        az_deg=sample.sun_azimuth,
                        zen_deg=sample.sun_zenith,
                        pixel_m=model.pixel_m,
                        heights_m=model.heights_m,
                        valid_mask=sample.valid_mask,
                    )
                    full_prior_2k = (p2k, s2k, pw2k, ps2k, pbs2k)

                for cy, cx in centers:
                    tgt_logits = _crop_around(logits_full.numpy(), cy, cx, target_size)
                    tgt_nir = _crop_around(norm_img[3:4], cy, cx, target_size)
                    tgt_label = _crop_around(sample.label, cy, cx, target_size)
                    tgt_water = _crop_around(water_full, cy, cx, target_size) if water_full is not None else None

                    priors_by_ctx: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
                    for ctx in source_sizes:
                        if sample.sun_angle_valid and sample.sun_azimuth is not None and sample.sun_zenith is not None:
                            if ctx == 2000 and full_prior_2k is not None:
                                p_ctx, s_ctx, pw_ctx, ps_ctx, pbs_ctx = full_prior_2k
                                p_tgt = _crop_around(p_ctx, cy, cx, target_size)
                                s_tgt = _crop_around(s_ctx, cy, cx, target_size)
                                pw_tgt = _crop_around(pw_ctx, cy, cx, target_size)
                                ps_tgt = _crop_around(ps_ctx, cy, cx, target_size)
                                pbs_tgt = _crop_around(pbs_ctx, cy, cx, target_size)
                            else:
                                c_src = _crop_around(cloud_full, cy, cx, ctx)
                                vm_src = _crop_around(sample.valid_mask, cy, cx, ctx)
                                p_ctx, s_ctx = prior_with_support(
                                    c_src,
                                    az_deg=sample.sun_azimuth,
                                    zen_deg=sample.sun_zenith,
                                    pixel_m=model.pixel_m,
                                    heights_m=model.heights_m,
                                    valid_mask=vm_src,
                                )
                                pw_ctx, _ = prior_with_support(
                                    c_src,
                                    az_deg=(sample.sun_azimuth + 180.0) % 360.0,
                                    zen_deg=sample.sun_zenith,
                                    pixel_m=model.pixel_m,
                                    heights_m=model.heights_m,
                                    valid_mask=vm_src,
                                )
                                ps_ctx, _ = prior_with_support(
                                    shuffle_cloud_map(c_src, seed=seed),
                                    az_deg=sample.sun_azimuth,
                                    zen_deg=sample.sun_zenith,
                                    pixel_m=model.pixel_m,
                                    heights_m=model.heights_m,
                                    valid_mask=vm_src,
                                )
                                pbs_ctx, _ = prior_with_support(
                                    block_shuffle_cloud_map(c_src, block_size=16, seed=seed),
                                    az_deg=sample.sun_azimuth,
                                    zen_deg=sample.sun_zenith,
                                    pixel_m=model.pixel_m,
                                    heights_m=model.heights_m,
                                    valid_mask=vm_src,
                                )
                                half_c = ctx // 2
                                p_tgt = _crop_around(p_ctx, half_c, half_c, target_size)
                                s_tgt = _crop_around(s_ctx, half_c, half_c, target_size)
                                pw_tgt = _crop_around(pw_ctx, half_c, half_c, target_size)
                                ps_tgt = _crop_around(ps_ctx, half_c, half_c, target_size)
                                pbs_tgt = _crop_around(pbs_ctx, half_c, half_c, target_size)
                            avail = np.ones((1, target_size, target_size), dtype=np.float32)
                        else:
                            z = np.zeros((target_size, target_size), dtype=np.float32)
                            p_tgt = s_tgt = pw_tgt = ps_tgt = pbs_tgt = z
                            avail = np.zeros((1, target_size, target_size), dtype=np.float32)

                        priors_by_ctx[ctx] = (
                            p_tgt[np.newaxis, ...].copy(),
                            s_tgt[np.newaxis, ...].copy(),
                            pw_tgt[np.newaxis, ...].copy(),
                            ps_tgt[np.newaxis, ...].copy(),
                            pbs_tgt[np.newaxis, ...].copy(),
                            avail,
                        )

                    items.append(
                        {
                            "patch_id": sample.patch_id,
                            "roi_id": sample.roi_id,
                            "logits": torch.from_numpy(tgt_logits.copy()).unsqueeze(0),
                            "nir": torch.from_numpy(tgt_nir.copy()).unsqueeze(0),
                            "label": tgt_label.copy(),
                            "water": tgt_water.copy() if tgt_water is not None else None,
                            "ctx": priors_by_ctx,
                        }
                    )
        return items

    train_items = _prepare_split("train", is_train=True)
    val_items = _prepare_split("val", is_train=False)
    eval_items = val_items if eval_split == "val" else _prepare_split(eval_split, is_train=False)

    # Always select best fusion epoch strictly on validation items (never test)
    cw = compute_class_weights([it["label"] for it in train_items]) if use_class_weights else None
    criterion = MaskedSegmentationLoss(ignore_index=IGNORE, class_weights=cw, dice_weight=dice_weight)

    def _fit_fusion_state(ctx_size: int, mode: str) -> dict[str, torch.Tensor]:
        seed_everything(seed)
        fusion = ShadowFusion()
        opt = torch.optim.AdamW(fusion.parameters(), lr=lr, weight_decay=1e-4)
        best_iou = -1.0
        best_state = {k: v.clone() for k, v in fusion.state_dict().items()}
        rng_ep = np.random.default_rng(seed)

        def _inputs(it: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            p, s, pw, ps, pbs, av = it["ctx"][ctx_size]
            if mode == "prior":
                p_use, s_use = p, s
            elif mode == "zero_prior":
                p_use, s_use = np.zeros_like(p), np.ones_like(s)
            elif mode == "support_only":
                p_use, s_use = np.zeros_like(p), s
            elif mode == "wrong_azimuth":
                p_use, s_use = pw, s
            elif mode == "shuffled":
                p_use, s_use = ps, s
            elif mode == "block_shuffled":
                p_use, s_use = pbs, s
            else:
                raise ValueError(mode)
            return torch.from_numpy(p_use), torch.from_numpy(s_use), torch.from_numpy(av)

        for _ in range(epochs):
            fusion.train()
            order = rng_ep.permutation(len(train_items))
            for idx in order:
                it = train_items[int(idx)]
                p_t, s_t, av_t = _inputs(it)
                opt.zero_grad()
                out = fusion(it["logits"], p_t.unsqueeze(0), it["nir"], av_t.unsqueeze(0), support=s_t.unsqueeze(0))
                loss = criterion(out, torch.from_numpy(it["label"]).unsqueeze(0).long())
                loss.backward()
                opt.step()

            fusion.eval()
            acc = ConfusionAccumulator()
            with torch.no_grad():
                for it in val_items:
                    p_t, s_t, av_t = _inputs(it)
                    out = fusion(it["logits"], p_t.unsqueeze(0), it["nir"], av_t.unsqueeze(0), support=s_t.unsqueeze(0))
                    pred = torch.argmax(out[0], dim=0).numpy().astype(np.uint8)
                    acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])
            m = acc.compute()
            if float(m["shadow_iou"]) >= best_iou:
                best_iou = float(m["shadow_iou"])
                best_state = {k: v.clone() for k, v in fusion.state_dict().items()}
        return best_state

    fitted_states: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
    arms_spec = [
        ("B4_soft_residual", "prior"),
        ("B5_zero_prior", "zero_prior"),
        ("B5_support_only", "support_only"),
        ("B6_wrong_azimuth", "wrong_azimuth"),
        ("B6_shuffled_cloud", "shuffled"),
        ("B6_block_shuffled", "block_shuffled"),
    ]
    for ctx in source_sizes:
        for arm_name, mode in arms_spec:
            fitted_states[(arm_name, ctx)] = _fit_fusion_state(ctx, mode)

    def _score_split(split_name_s: str, split_items: list[dict[str, Any]]) -> dict[str, Any]:
        b1_acc = ConfusionAccumulator()
        for it in split_items:
            pred = torch.argmax(it["logits"][0], dim=0).numpy().astype(np.uint8)
            b1_acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])
        results: list[dict[str, Any]] = [
            {"arm": "B1_unet", "source_size": target_size, **b1_acc.compute(), "confusion_matrices": b1_acc.to_confusion_dict()}
        ]

        accs: dict[tuple[str, int], ConfusionAccumulator] = {}
        for ctx in source_sizes:
            b3_acc = ConfusionAccumulator()
            for it in split_items:
                p, s, _, _, _, av = it["ctx"][ctx]
                active = (av[0] > 0.5) & (s[0] > 0.0)
                pen = (1.0 - (p[0] > 0.1).astype(np.float32)) * active.astype(np.float32) * 1e4
                lg = it["logits"][0].numpy().copy()
                lg[3] -= pen
                pred = np.argmax(lg, axis=0).astype(np.uint8)
                b3_acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])
            results.append(
                {"arm": "B3_hard_geometry", "source_size": ctx, **b3_acc.compute(), "confusion_matrices": b3_acc.to_confusion_dict()}
            )

            for arm_name, mode in arms_spec:
                fusion = ShadowFusion()
                fusion.load_state_dict(fitted_states[(arm_name, ctx)])
                fusion.eval()
                final_acc = ConfusionAccumulator()
                sup_vals = []
                with torch.no_grad():
                    for it in split_items:
                        p, s, pw, ps, pbs, av = it["ctx"][ctx]
                        if mode == "prior":
                            p_use, s_use = p, s
                        elif mode == "zero_prior":
                            p_use, s_use = np.zeros_like(p), np.ones_like(s)
                        elif mode == "support_only":
                            p_use, s_use = np.zeros_like(p), s
                        elif mode == "wrong_azimuth":
                            p_use, s_use = pw, s
                        elif mode == "shuffled":
                            p_use, s_use = ps, s
                        else:
                            p_use, s_use = pbs, s
                        p_t, s_t, av_t = torch.from_numpy(p_use), torch.from_numpy(s_use), torch.from_numpy(av)
                        sup_vals.append(float(s_t.mean().item()))
                        out = fusion(it["logits"], p_t.unsqueeze(0), it["nir"], av_t.unsqueeze(0), support=s_t.unsqueeze(0))
                        pred = torch.argmax(out[0], dim=0).numpy().astype(np.uint8)
                        final_acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])
                results.append(
                    {
                        "arm": arm_name,
                        "source_size": ctx,
                        "mean_support": float(np.mean(sup_vals)) if sup_vals else 0.0,
                        **final_acc.compute(),
                        "confusion_matrices": final_acc.to_confusion_dict(),
                    }
                )
                accs[(arm_name, ctx)] = final_acc

        paired_b4_vs_b5: list[dict[str, Any]] = []
        leave_one_scene_out: list[dict[str, Any]] = []
        from shadowsense.evaluation.metrics import compute_metrics_from_confusion
        for ctx in source_sizes:
            diff_sup = paired_roi_bootstrap(
                accs[("B5_support_only", ctx)].roi_confusions,
                accs[("B4_soft_residual", ctx)].roi_confusions,
                n_bootstrap=500,
                seed=seed,
            )
            diff_zero = paired_roi_bootstrap(
                accs[("B5_zero_prior", ctx)].roi_confusions,
                accs[("B4_soft_residual", ctx)].roi_confusions,
                n_bootstrap=500,
                seed=seed,
            )
            diff_bshuf = paired_roi_bootstrap(
                accs[("B6_block_shuffled", ctx)].roi_confusions,
                accs[("B4_soft_residual", ctx)].roi_confusions,
                n_bootstrap=500,
                seed=seed,
            )
            paired_b4_vs_b5.append(
                {
                    "source_size": ctx,
                    "vs_support_only": diff_sup,
                    "vs_zero_prior": diff_zero,
                    "vs_block_shuffled": diff_bshuf,
                }
            )
            b4_rois = accs[("B4_soft_residual", ctx)].roi_confusions
            sup_rois = accs[("B5_support_only", ctx)].roi_confusions
            for dropped in sorted(b4_rois.keys()):
                keep = [r for r in b4_rois if r != dropped]
                if not keep:
                    continue
                b4_m = np.sum([b4_rois[r] for r in keep], axis=0)
                sup_m = np.sum([sup_rois[r] for r in keep], axis=0)
                b4_iou = float(compute_metrics_from_confusion(b4_m)["shadow_iou"])
                sup_iou = float(compute_metrics_from_confusion(sup_m)["shadow_iou"])
                leave_one_scene_out.append(
                    {
                        "source_size": ctx,
                        "dropped_roi": dropped,
                        "b4_minus_support_only": b4_iou - sup_iou,
                        "b4_iou": b4_iou,
                        "support_only_iou": sup_iou,
                    }
                )

        eval_scene_counts = [
            {
                "roi_id": it["roi_id"],
                "valid_pixels": int(np.sum(it["label"] != IGNORE)),
                "shadow_pixels": int(np.sum(it["label"] == 3)),
                "water_pixels": int(np.sum((it["water"] == True) & (it["label"] != IGNORE))) if it["water"] is not None else 0,
                "clear_water_pixels": int(np.sum((it["water"] == True) & (it["label"] == 0))) if it["water"] is not None else 0,
            }
            for it in split_items
        ]
        return {
            "n_train_targets": len(train_items),
            "n_eval_scenes": len(split_items),
            "oof_folds": oof_folds if oof_models else 0,
            "oof_folds_rois": oof_fold_lists,
            "use_class_weights": use_class_weights,
            "dice_weight": dice_weight,
            "eval_split": split_name_s,
            "selection_split": "val",
            "target_size": target_size,
            "eval_scene_central_counts": eval_scene_counts,
            "results": results,
            "paired_b4_comparisons": paired_b4_vs_b5,
            "leave_one_scene_out": leave_one_scene_out,
        }

    out_payload = _score_split(eval_split, eval_items)
    if eval_split != "val":
        out_payload["val_results"] = _score_split("val", val_items)
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Review p.7 synthetic and p.9 OOF context experiments.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional 2000px CloudSEN12+ manifest.")
    parser.add_argument("--baseline-checkpoint", type=Path, default=None)
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--oof-folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/context_study.json"))
    args = parser.parse_args()

    payload: dict[str, Any] = {"synthetic": run_synthetic_source_availability()}
    if args.manifest is not None and args.baseline_checkpoint is not None:
        from shadowsense.data.registry import collect_run_provenance, load_manifest

        ctx_df = load_manifest(args.manifest, verify=False)
        rcs = run_real_context_study(
            manifest_path=args.manifest,
            baseline_checkpoint=args.baseline_checkpoint,
            eval_split=args.eval_split,
            oof_folds=args.oof_folds,
            epochs=args.epochs,
            use_class_weights=not args.no_class_weights,
            dice_weight=args.dice_weight,
        )
        rcs["provenance"] = collect_run_provenance(
            args.manifest,
            ctx_df,
            transforms=["central_target_crop", f"target_size={rcs.get('target_size')}", "dice_weight"],
            seed=42,
            sampling_seed=42,
        )
        payload["real_context_study"] = rcs

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
