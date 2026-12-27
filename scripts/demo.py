"""Reproducible 3-minute Phase E walkthrough demo (valid vs fallback geometry + visual panel)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from shadowsense.data.loader import CLEAR, IGNORE, SHADOW, read_geotiff
from shadowsense.data.registry import load_manifest
from shadowsense.inference import run_patch_inference


def _rgb_preview(image: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    rgb = np.stack([image[2], image[1], image[0]], axis=-1).astype(np.float32)
    valid_vals = rgb[valid_mask]
    if valid_vals.size > 0:
        lo, hi = np.percentile(valid_vals, [2, 98])
        hi = max(hi, lo + 1.0)
        rgb = np.clip((rgb - lo) / (hi - lo), 0.0, 1.0)
    else:
        rgb = np.zeros_like(rgb)
    rgb[~valid_mask] = 0.15
    return rgb


def run_demo(
    manifest_path: Path,
    checkpoint_path: Path,
    artifacts_dir: Path,
    out_image: Path,
    patch_id: str | None = None,
) -> dict[str, Any]:
    """Run a side-by-side demo on one geometry-available patch and one fallback/second patch."""
    df = load_manifest(manifest_path, verify=False)
    valid_rows = df[(df["split"] == "test") & (df["sun_angle_valid"].astype(bool))]
    fallback_rows = df[(df["split"] == "test") & (~df["sun_angle_valid"].astype(bool))]
    if valid_rows.empty:
        valid_rows = df[df["sun_angle_valid"].astype(bool)]

    if patch_id is not None:
        matched = df[df["patch_id"].astype(str) == patch_id]
        if matched.empty:
            raise ValueError(f"Unknown patch_id={patch_id!r} in {manifest_path}")
        first_row = matched.iloc[0]
    else:
        first_row = valid_rows.iloc[0]

    rows_to_show = [("Primary Demo Patch", first_row)]
    if not fallback_rows.empty:
        rows_to_show.append(("Missing Angles -> Spectral Fallback", fallback_rows.iloc[0]))
    else:
        other = valid_rows[valid_rows["patch_id"].astype(str) != str(first_row["patch_id"])]
        if not other.empty:
            rows_to_show.append(("Second Test Scene (Partial Support)", other.iloc[0]))

    cmap_cls = mcolors.ListedColormap(["#2e7d32", "#ffffff", "#b3e5fc", "#6a1b9a"])
    norm_cls = mcolors.BoundaryNorm([0, 1, 2, 3, 4], cmap_cls.N)

    fig, axes = plt.subplots(len(rows_to_show), 4, figsize=(13.5, 3.6 * len(rows_to_show)))
    if len(rows_to_show) == 1:
        axes = axes[np.newaxis, :]

    records: list[dict[str, Any]] = []
    for r_idx, (row_title, row) in enumerate(rows_to_show):
        res, arrays = run_patch_inference(
            patch_row=row,
            checkpoint_path=checkpoint_path,
            model_id=checkpoint_path.parent.name,
            artifacts_dir=artifacts_dir,
            include_eval=True,
        )
        records.append(
            {
                "case": row_title,
                "patch_id": res.patch_id,
                "geometry_status": res.geometry_status,
                "context_coverage": res.context_coverage,
                "zero_support_fraction": res.zero_support_fraction,
                "eval_metrics": res.eval_metrics,
                "mask_path": res.mask_path,
            }
        )

        ax_row = axes[r_idx]
        short_id = res.patch_id if len(res.patch_id) <= 28 else f"{res.patch_id[:16]}...{res.patch_id[-8:]}"
        ax_row[0].imshow(_rgb_preview(arrays["image"], arrays["valid_mask"]))
        ax_row[0].set_title(f"{row_title}\nRGB ({short_id})", fontsize=8.8)

        im_p = ax_row[1].imshow(arrays["prior"], cmap="magma", vmin=0.0, vmax=1.0)
        ax_row[1].set_title(f"Shadow Prior\nstatus={res.geometry_status}", fontsize=9)
        fig.colorbar(im_p, ax=ax_row[1], fraction=0.046, pad=0.04)

        im_s = ax_row[2].imshow(arrays["support"], cmap="cividis", vmin=0.0, vmax=1.0)
        ax_row[2].set_title(f"Source Support\nmean={res.context_coverage:.1%}", fontsize=9)
        fig.colorbar(im_s, ax=ax_row[2], fraction=0.046, pad=0.04)

        pred_m = np.ma.masked_where(arrays["pred_mask"] == IGNORE, arrays["pred_mask"])
        cmap_use = cmap_cls.copy()
        cmap_use.set_bad(color="#263238")
        ax_row[3].imshow(pred_m, cmap=cmap_use, norm=norm_cls, interpolation="nearest")
        iou = (res.eval_metrics or {}).get("shadow_iou")
        cwr = (res.eval_metrics or {}).get("clear_water_retention")
        iou_s = f"{iou:.3f}" if iou is not None else "N/A"
        cwr_s = f"{cwr:.1%}" if cwr is not None else "N/A"
        ax_row[3].set_title(f"Predicted Mask\nIoU={iou_s}, WaterRet={cwr_s}", fontsize=9)

        for ax in ax_row:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    out_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_image, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"figure": str(out_image), "cases": records}


def run_b1_vs_b3_demo(
    manifest_path: Path,
    b1_checkpoint: Path,
    b3_checkpoint: Path,
    b4_checkpoint: Path | None,
    artifacts_dir: Path,
    out_image: Path,
    patch_id: str | None = None,
) -> dict[str, Any]:
    """Render side-by-side B1 vs B3 (+ exploratory B4) highlighting recovered clear water and lost shadows."""
    df = load_manifest(manifest_path, verify=False)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        test_df = df.reset_index(drop=True)

    if patch_id is not None:
        matched = df[df["patch_id"].astype(str) == patch_id]
        if matched.empty:
            raise ValueError(f"Unknown patch_id={patch_id!r} in {manifest_path}")
        row = matched.iloc[0]
    else:
        row = test_df.iloc[0]

    r_b1, a_b1 = run_patch_inference(row, b1_checkpoint, b1_checkpoint.parent.name, artifacts_dir, include_eval=True)
    r_b3, a_b3 = run_patch_inference(row, b3_checkpoint, b3_checkpoint.parent.name, artifacts_dir, include_eval=True)
    r_b4, a_b4 = (
        run_patch_inference(row, b4_checkpoint, b4_checkpoint.parent.name, artifacts_dir, include_eval=True)
        if b4_checkpoint is not None
        else (None, None)
    )

    label = a_b1.get("label")
    valid = a_b1["valid_mask"] & (label != IGNORE if label is not None else True)
    p1 = a_b1["pred_mask"]
    p3 = a_b3["pred_mask"]

    water_bool = np.zeros_like(valid)
    w_uri = row.get("water_mask_uri") if hasattr(row, "get") else getattr(row, "water_mask_uri", None)
    if w_uri and Path(str(w_uri)).exists():
        w_arr, _ = read_geotiff(str(w_uri))
        water_bool = w_arr[0] == 1

    recovered_water = valid & water_bool & (label == CLEAR) & (p1 == SHADOW) & (p3 == CLEAR)
    lost_true_shadow = valid & (label == SHADOW) & (p1 == SHADOW) & (p3 != SHADOW)

    n_cols = 5 if a_b4 is not None else 4
    fig, axes = plt.subplots(1, n_cols, figsize=(3.4 * n_cols, 3.8))
    cmap_cls = mcolors.ListedColormap(["#2e7d32", "#ffffff", "#b3e5fc", "#6a1b9a"])
    norm_cls = mcolors.BoundaryNorm([0, 1, 2, 3, 4], cmap_cls.N)
    cmap_use = cmap_cls.copy()
    cmap_use.set_bad(color="#263238")

    short_id = r_b1.patch_id if len(r_b1.patch_id) <= 26 else f"{r_b1.patch_id[:14]}...{r_b1.patch_id[-8:]}"
    axes[0].imshow(_rgb_preview(a_b1["image"], a_b1["valid_mask"]))
    axes[0].set_title(f"RGB ({short_id})\nMean sup={r_b3.context_coverage:.1%}", fontsize=8.5)

    if label is not None:
        axes[1].imshow(np.ma.masked_where(label == IGNORE, label), cmap=cmap_use, norm=norm_cls, interpolation="nearest")
        axes[1].set_title("Reference Mask\n(0=Clear, 3=Shadow)", fontsize=8.5)
    else:
        axes[1].imshow(a_b3["support"], cmap="cividis", vmin=0.0, vmax=1.0)
        axes[1].set_title("Spatial Support", fontsize=8.5)

    cwr1 = (r_b1.eval_metrics or {}).get("clear_water_retention")
    iou1 = (r_b1.eval_metrics or {}).get("shadow_iou")
    axes[2].imshow(np.ma.masked_where(p1 == IGNORE, p1), cmap=cmap_use, norm=norm_cls, interpolation="nearest")
    axes[2].set_title(
        f"B1 Spectral U-Net\nIoU={iou1:.3f} | WaterRet={cwr1:.1%}" if cwr1 is not None else f"B1 IoU={iou1:.3f}",
        fontsize=8.5,
    )

    cwr3 = (r_b3.eval_metrics or {}).get("clear_water_retention")
    iou3 = (r_b3.eval_metrics or {}).get("shadow_iou")
    axes[3].imshow(np.ma.masked_where(p3 == IGNORE, p3), cmap=cmap_use, norm=norm_cls, interpolation="nearest")
    axes[3].set_title(
        f"B3 Hard Filter\nIoU={iou3:.3f} | WaterRet={cwr3:.1%}\n+RecWater={int(recovered_water.sum()):,} | -LostShad={int(lost_true_shadow.sum()):,}"
        if cwr3 is not None
        else f"B3 IoU={iou3:.3f}\n+RecWater={int(recovered_water.sum()):,} | -LostShad={int(lost_true_shadow.sum()):,}",
        fontsize=8.0,
    )

    if a_b4 is not None and r_b4 is not None:
        p4 = a_b4["pred_mask"]
        cwr4 = (r_b4.eval_metrics or {}).get("clear_water_retention")
        iou4 = (r_b4.eval_metrics or {}).get("shadow_iou")
        axes[4].imshow(np.ma.masked_where(p4 == IGNORE, p4), cmap=cmap_use, norm=norm_cls, interpolation="nearest")
        axes[4].set_title(
            f"B4 Soft (Research Ref)\nIoU={iou4:.3f} | WaterRet={cwr4:.1%}" if cwr4 is not None else f"B4 IoU={iou4:.3f}",
            fontsize=8.2,
        )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    out_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_image, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {
        "mode": "b1_vs_b3",
        "figure": str(out_image),
        "patch_id": r_b1.patch_id,
        "recovered_clear_water_pixels": int(recovered_water.sum()),
        "lost_true_shadow_pixels": int(lost_true_shadow.sum()),
        "b1_metrics": r_b1.eval_metrics,
        "b3_metrics": r_b3.eval_metrics,
        "b4_metrics": r_b4.eval_metrics if r_b4 is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-minute ShadowSense visual demo.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/smoke_manifest.parquet"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/runs/hybrid_soft_residual_b4_f100_s42/best.pt"),
    )
    parser.add_argument("--b1-checkpoint", type=Path, default=None)
    parser.add_argument("--b3-checkpoint", type=Path, default=None)
    parser.add_argument("--b4-checkpoint", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-image", type=Path, default=Path("artifacts/figures/demo_walkthrough.png"))
    parser.add_argument("--patch-id", type=str, default=None)
    args = parser.parse_args()

    if args.b1_checkpoint is not None and args.b3_checkpoint is not None:
        out = run_b1_vs_b3_demo(
            manifest_path=args.manifest,
            b1_checkpoint=args.b1_checkpoint,
            b3_checkpoint=args.b3_checkpoint,
            b4_checkpoint=args.b4_checkpoint,
            artifacts_dir=args.artifacts_dir,
            out_image=args.out_image,
            patch_id=args.patch_id,
        )
    else:
        out = run_demo(
            manifest_path=args.manifest,
            checkpoint_path=args.checkpoint,
            artifacts_dir=args.artifacts_dir,
            out_image=args.out_image,
            patch_id=args.patch_id,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
