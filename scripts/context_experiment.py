"""Synthetic source-availability benchmark (Review p.7) and 256/509/2000 context study (Review p.9)."""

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
import torch.nn.functional as F

from shadowsense.data.loader import IGNORE, load_patch, normalize_bands, read_geotiff
from shadowsense.data.registry import load_manifest
from shadowsense.evaluation.bootstrap import paired_roi_bootstrap
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.geometry.projection import (
    DEFAULT_HEIGHTS_M,
    compute_displacement_pixels,
    prior_with_support,
    shift,
    shuffle_cloud_map,
)
from shadowsense.inference import load_model_from_checkpoint
from shadowsense.models.fusion import ShadowFusion
from shadowsense.models.losses import MaskedSegmentationLoss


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


def _center_crop(arr: np.ndarray, size: int) -> np.ndarray:
    H, W = arr.shape[-2], arr.shape[-1]
    r0 = (H - size) // 2
    c0 = (W - size) // 2
    return arr[..., r0 : r0 + size, c0 : c0 + size]


def run_real_context_study(
    manifest_path: Path,
    baseline_checkpoint: Path,
    target_size: int = 256,
    source_sizes: tuple[int, ...] = (256, 509, 2000),
    epochs: int = 12,
    lr: float = 5e-4,
    seed: int = 42,
    eval_split: str = "val",
) -> dict[str, Any]:
    """Hold central 256x256 target & baseline B1 logits fixed while varying source context width."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = load_manifest(manifest_path, verify=True)
    model, payload = load_model_from_checkpoint(baseline_checkpoint, device="cpu")
    norm_stats = payload.get("norm_stats", {})
    mean = norm_stats.get("mean")
    std = norm_stats.get("std")
    scale = float(norm_stats.get("radiometric_scale", 10000.0))

    def _prepare_split(split_name: str) -> list[dict[str, Any]]:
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
                norm_img = normalize_bands(
                    sample.image, mean=mean, std=std, radiometric_scale=scale, valid_mask=sample.valid_mask
                )
                img_t = torch.from_numpy(norm_img).unsqueeze(0)
                logits_full = model.backbone(img_t)[0]  # (4, H, W)
                probs_full = torch.softmax(logits_full, dim=0)
                cloud_full = (probs_full[1] + probs_full[2]).numpy().astype(np.float32)

                water_full = None
                if hasattr(row, "water_mask_uri") and row.water_mask_uri and not pd.isna(row.water_mask_uri):
                    w_arr, _ = read_geotiff(row.water_mask_uri)
                    water_full = w_arr[0] == 1

                # Fixed central target tensors (identical across all source_sizes)
                tgt_logits = _center_crop(logits_full.numpy(), target_size)
                tgt_nir = _center_crop(norm_img[3:4], target_size)
                tgt_label = _center_crop(sample.label, target_size)
                tgt_water = _center_crop(water_full, target_size) if water_full is not None else None

                # Compute priors/supports over each source window, then center-crop to target_size
                priors_by_ctx: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
                for ctx in source_sizes:
                    if sample.sun_angle_valid and sample.sun_azimuth is not None and sample.sun_zenith is not None:
                        c_src = _center_crop(cloud_full, ctx)
                        vm_src = _center_crop(sample.valid_mask, ctx)
                        p_ctx, s_ctx = prior_with_support(
                            c_src,
                            az_deg=sample.sun_azimuth,
                            zen_deg=sample.sun_zenith,
                            pixel_m=model.pixel_m,
                            heights_m=model.heights_m,
                            valid_mask=vm_src,
                        )
                        p_wrong, _ = prior_with_support(
                            c_src,
                            az_deg=(sample.sun_azimuth + 180.0) % 360.0,
                            zen_deg=sample.sun_zenith,
                            pixel_m=model.pixel_m,
                            heights_m=model.heights_m,
                            valid_mask=vm_src,
                        )
                        p_shuf, _ = prior_with_support(
                            shuffle_cloud_map(c_src, seed=seed),
                            az_deg=sample.sun_azimuth,
                            zen_deg=sample.sun_zenith,
                            pixel_m=model.pixel_m,
                            heights_m=model.heights_m,
                            valid_mask=vm_src,
                        )
                        p_tgt = _center_crop(p_ctx, target_size)
                        s_tgt = _center_crop(s_ctx, target_size)
                        pw_tgt = _center_crop(p_wrong, target_size)
                        ps_tgt = _center_crop(p_shuf, target_size)
                        avail = np.ones((1, target_size, target_size), dtype=np.float32)
                    else:
                        z = np.zeros((target_size, target_size), dtype=np.float32)
                        p_tgt = s_tgt = pw_tgt = ps_tgt = z
                        avail = np.zeros((1, target_size, target_size), dtype=np.float32)

                    priors_by_ctx[ctx] = (
                        p_tgt[np.newaxis, ...],
                        s_tgt[np.newaxis, ...],
                        pw_tgt[np.newaxis, ...],
                        ps_tgt[np.newaxis, ...],
                        avail,
                    )

                items.append(
                    {
                        "patch_id": sample.patch_id,
                        "roi_id": sample.roi_id,
                        "logits": torch.from_numpy(tgt_logits).unsqueeze(0),
                        "nir": torch.from_numpy(tgt_nir).unsqueeze(0),
                        "label": tgt_label,
                        "water": tgt_water,
                        "ctx": priors_by_ctx,
                    }
                )
        return items

    train_items = _prepare_split("train")
    eval_items = _prepare_split(eval_split)

    # Evaluate fixed B1 baseline on central target
    b1_acc = ConfusionAccumulator()
    for it in eval_items:
        pred = torch.argmax(it["logits"][0], dim=0).numpy().astype(np.uint8)
        b1_acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])
    results: list[dict[str, Any]] = [{"arm": "B1_unet", "source_size": target_size, **b1_acc.compute()}]

    criterion = MaskedSegmentationLoss(ignore_index=IGNORE)

    def _fit_and_eval_fusion(arm_name: str, ctx_size: int, mode: str) -> tuple[dict[str, Any], ConfusionAccumulator]:
        fusion = ShadowFusion()
        opt = torch.optim.AdamW(fusion.parameters(), lr=lr, weight_decay=1e-4)
        best_iou = -1.0
        best_state = {k: v.clone() for k, v in fusion.state_dict().items()}

        def _inputs(it: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            p, s, pw, ps, av = it["ctx"][ctx_size]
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
                raise ValueError(mode)
            return torch.from_numpy(p_use), torch.from_numpy(s_use), torch.from_numpy(av)

        for _ in range(epochs):
            fusion.train()
            for it in train_items:
                p_t, s_t, av_t = _inputs(it)
                opt.zero_grad()
                out = fusion(it["logits"], p_t.unsqueeze(0), it["nir"], av_t.unsqueeze(0), support=s_t.unsqueeze(0))
                loss = criterion(out, torch.from_numpy(it["label"]).unsqueeze(0).long())
                loss.backward()
                opt.step()

            fusion.eval()
            acc = ConfusionAccumulator()
            with torch.no_grad():
                for it in eval_items:
                    p_t, s_t, av_t = _inputs(it)
                    out = fusion(it["logits"], p_t.unsqueeze(0), it["nir"], av_t.unsqueeze(0), support=s_t.unsqueeze(0))
                    pred = torch.argmax(out[0], dim=0).numpy().astype(np.uint8)
                    acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])
            m = acc.compute()
            if float(m["shadow_iou"]) >= best_iou:
                best_iou = float(m["shadow_iou"])
                best_state = {k: v.clone() for k, v in fusion.state_dict().items()}

        fusion.load_state_dict(best_state)
        fusion.eval()
        final_acc = ConfusionAccumulator()
        sup_vals = []
        with torch.no_grad():
            for it in eval_items:
                p_t, s_t, av_t = _inputs(it)
                sup_vals.append(float(s_t.mean().item()))
                out = fusion(it["logits"], p_t.unsqueeze(0), it["nir"], av_t.unsqueeze(0), support=s_t.unsqueeze(0))
                pred = torch.argmax(out[0], dim=0).numpy().astype(np.uint8)
                final_acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])
        res = {
            "arm": arm_name,
            "source_size": ctx_size,
            "mean_support": float(np.mean(sup_vals)) if sup_vals else 0.0,
            **final_acc.compute(),
        }
        return res, final_acc

    accs: dict[tuple[str, int], ConfusionAccumulator] = {}
    for ctx in source_sizes:
        # B3 hard filter
        b3_acc = ConfusionAccumulator()
        for it in eval_items:
            p, s, _, _, av = it["ctx"][ctx]
            active = (av[0] > 0.5) & (s[0] > 0.0)
            pen = (1.0 - (p[0] > 0.1).astype(np.float32)) * active.astype(np.float32) * 1e4
            lg = it["logits"][0].numpy().copy()
            lg[3] -= pen
            pred = np.argmax(lg, axis=0).astype(np.uint8)
            b3_acc.update(pred, it["label"], roi_id=it["roi_id"], water_mask=it["water"])
        results.append({"arm": "B3_hard_geometry", "source_size": ctx, **b3_acc.compute()})

        for arm_name, mode in [
            ("B4_soft_residual", "prior"),
            ("B5_zero_prior", "zero_prior"),
            ("B5_support_only", "support_only"),
            ("B6_wrong_azimuth", "wrong_azimuth"),
            ("B6_shuffled_cloud", "shuffled"),
        ]:
            res, acc = _fit_and_eval_fusion(arm_name, ctx, mode)
            results.append(res)
            accs[(arm_name, ctx)] = acc

    paired_b4_vs_b5: list[dict[str, Any]] = []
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
        paired_b4_vs_b5.append({"source_size": ctx, "vs_support_only": diff_sup, "vs_zero_prior": diff_zero})

    return {
        "n_train_scenes": len(train_items),
        "n_eval_scenes": len(eval_items),
        "eval_split": eval_split,
        "target_size": target_size,
        "results": results,
        "paired_b4_comparisons": paired_b4_vs_b5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Review p.7 synthetic and p.9 context experiments.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional 2000px CloudSEN12+ manifest.")
    parser.add_argument("--baseline-checkpoint", type=Path, default=None)
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/context_study.json"))
    args = parser.parse_args()

    payload: dict[str, Any] = {"synthetic": run_synthetic_source_availability()}
    if args.manifest is not None and args.baseline_checkpoint is not None:
        payload["real_context_study"] = run_real_context_study(
            manifest_path=args.manifest,
            baseline_checkpoint=args.baseline_checkpoint,
            eval_split=args.eval_split,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
