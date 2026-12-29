"""Reproduce publication figures and budget pixel tables from stored evaluation counts (Week 9-10)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scripts.audit import audit_manifest
except ModuleNotFoundError:
    from audit import audit_manifest


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def plot_509_label_curves_and_water(
    eval_dir: Path,
    figures_dir: Path,
) -> Path:
    """Plot 509x509 label-budget curves (seed 42) and 25% 3-seed water retention vs IoU."""
    test_w05 = _load_json(eval_dir / "locked_test_509_w05.json")["results"]
    val_w05 = _load_json(eval_dir / "val_w05_25pct_3seeds.json")["results"]
    b0_test = _load_json(eval_dir / "locked_test_509_b0.json")["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: 509x509 test label curve (seed=42)
    variants = [
        ("B1_unet", "B1 Spectral U-Net", "-o", "#1f77b4"),
        ("B3_hard_geometry", "B3 Hard Geometry (support>0)", "-s", "#2ca02c"),
        ("B4_soft_residual", "B4 Soft Residual", "-^", "#d62728"),
        ("B5_support_only", "B5 Support-Only Control", "--D", "#9467bd"),
        ("B5_zero_prior", "B5 Zero-Prior Control", ":x", "#8c564b"),
        ("B6_wrong_azimuth", "B6 Wrong Azimuth (180°)", "-.v", "#7f7f7f"),
    ]
    fractions = [0.1, 0.25, 0.5, 1.0]
    pct_labels = ["10%", "25%", "50%", "100%"]

    for var, label, fmt, color in variants:
        ys = []
        for fr in fractions:
            match = [
                r for r in test_w05
                if r["variant"] == var and abs(float(r["label_fraction"]) - fr) < 1e-6 and int(r["seed"]) == 42
            ]
            ys.append(match[0]["shadow_iou"] if match else np.nan)
        ax1.plot([f * 100 for f in fractions], ys, fmt, label=label, color=color, linewidth=1.8, markersize=6)

    sen2cor = [r for r in b0_test if r["model"] == "B0_sen2cor_scl"]
    if sen2cor:
        ax1.axhline(
            sen2cor[0]["shadow_iou"],
            color="#ff7f0e",
            linestyle="--",
            linewidth=1.5,
            label=f"B0 Sen2Cor SCL ({sen2cor[0]['shadow_iou']:.3f})",
        )

    ax1.set_title("509×509 Locked Test Shadow IoU vs. Label Budget (seed 42)")
    ax1.set_xlabel("Labeled Training ROI Budget (%)")
    ax1.set_ylabel("Pooled Shadow IoU (Locked Test)")
    ax1.set_xticks([10, 25, 50, 100])
    ax1.set_xticklabels(pct_labels)
    ax1.set_ylim(0.14, 0.31)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.8, loc="lower left")

    # Right: 25%-label 3-seed (42, 43, 44) clear-water retention vs shadow IoU
    bar_variants = [
        ("B1_unet", "B1 U-Net", "#1f77b4"),
        ("B3_hard_geometry", "B3 Hard Geo", "#2ca02c"),
        ("B4_soft_residual", "B4 Soft Res", "#d62728"),
        ("B5_support_only", "B5 Support", "#9467bd"),
        ("B6_wrong_azimuth", "B6 Wrong Az", "#7f7f7f"),
    ]
    x = np.arange(len(bar_variants))
    width = 0.36

    val_means, val_stds, test_means, test_stds = [], [], [], []
    for var, _, _ in bar_variants:
        vr = [r["clear_water_retention"] * 100.0 for r in val_w05 if r["variant"] == var]
        tr = [
            r["clear_water_retention"] * 100.0
            for r in test_w05
            if r["variant"] == var and abs(float(r["label_fraction"]) - 0.25) < 1e-6
        ]
        val_means.append(float(np.mean(vr)))
        val_stds.append(float(np.std(vr)))
        test_means.append(float(np.mean(tr)))
        test_stds.append(float(np.std(tr)))

    ax2.bar(x - width / 2, val_means, width, yerr=val_stds, capsize=4, label="Validation (10 ROIs)", color="#4c78a8")
    ax2.bar(x + width / 2, test_means, width, yerr=test_stds, capsize=4, label="Locked Test (10 ROIs)", color="#f58518")
    ax2.set_title("True Clear-Water Retention at 25% Labels (3-Seed Mean ± SD)")
    ax2.set_ylabel("True Clear-Water Retention (%) [Clear -> Clear]")
    ax2.set_xticks(x)
    ax2.set_xticklabels([b[1] for b in bar_variants], rotation=15, fontsize=8.5)
    ax2.set_ylim(0, 75)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    out_path = figures_dir / "fig1_509_label_budget_and_water.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_context_window_oof(eval_dir: Path, figures_dir: Path) -> Path:
    """Plot 2,000x2,000 3-fold OOF context study on val and locked test splits."""
    val_ctx = _load_json(eval_dir / "context_study_2000_oof.json")["real_context_study"]
    test_ctx = _load_json(eval_dir / "locked_test_2000_context_oof.json")["real_context_study"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=False)
    panels = [
        (axes[0], val_ctx, f"Validation 3-Fold OOF ({val_ctx['n_eval_scenes']} scenes)"),
        (axes[1], test_ctx, f"Locked Test 3-Fold OOF ({test_ctx['n_eval_scenes']} scenes)"),
    ]
    ctx_sizes = [256, 509, 2000]
    arms = [
        ("B1_unet", "B1 U-Net (Target Only)", "--o", "#1f77b4"),
        ("B5_zero_prior", "B5 Zero-Prior Control", ":x", "#8c564b"),
        ("B4_soft_residual", "B4 Soft Residual", "-^", "#d62728"),
        ("B5_support_only", "B5 Support-Only Control", "--D", "#9467bd"),
        ("B6_wrong_azimuth", "B6 Wrong Azimuth (180°)", "-.v", "#7f7f7f"),
        ("B6_shuffled_cloud", "B6 Shuffled Cloud Control", "-.s", "#e377c2"),
        ("B6_block_shuffled", "B6 Block-Shuffled (16px)", ":*", "#17becf"),
    ]

    for ax, study, title in panels:
        rows = study["results"]
        for arm, label, fmt, color in arms:
            ys = []
            for sz in ctx_sizes:
                m = [r for r in rows if r["arm"] == arm and int(r["source_size"]) == sz]
                if not m and arm == "B1_unet":
                    m = [r for r in rows if r["arm"] == arm]
                ys.append(m[0]["shadow_iou"] if m else np.nan)
            ax.plot([0, 1, 2], ys, fmt, label=label, color=color, linewidth=1.8, markersize=6)
        ax.set_title(title)
        ax.set_xlabel("Source Context Width Available to Projection")
        ax.set_ylabel("Central 256×256 Pooled Shadow IoU")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["256 px", "509 px", "2,000 px"])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.6, loc="best")

    fig.tight_layout()
    out_path = figures_dir / "fig2_context_window_oof.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_support_height_and_efficiency(eval_dir: Path, figures_dir: Path) -> Path:
    """Plot synthetic source availability, E06 height sensitivity, and memory/latency benchmarks."""
    ctx = _load_json(eval_dir / "context_study_2000_oof.json")["synthetic"]
    e06 = _load_json(eval_dir / "e06_height_sensitivity.json")["sweeps"]
    prof = _load_json(eval_dir / "cpu_profile.json")["profiles"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Left: Synthetic source availability across patch widths
    avail = ctx["source_availability_table"]
    szas = [row["solar_zenith_deg"] for row in avail]
    x = np.arange(len(szas))
    w = 0.25
    ax1.bar(x - w, [r["support_256px_pct"] for r in avail], w, label="256×256 crop", color="#9ecae1")
    ax1.bar(x, [r["support_509px_pct"] for r in avail], w, label="509×509 crop", color="#4292c6")
    ax1.bar(x + w, [r["support_2000px_pct"] for r in avail], w, label="2,000×2,000 scene", color="#084594")
    ax1.set_title("Cloud-Source Geometric Support vs. Patch Size (0.5–8 km)")
    ax1.set_xlabel("Solar Zenith Angle (deg)")
    ax1.set_ylabel("In-Bounds Source Support (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(z)}°" for z in szas])
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5, loc="upper right")

    # Right: Height sensitivity (E06) & streaming memory/latency summary
    sweeps = [s["sweep"] for s in e06]
    sups = [s["mean_support"] * 100.0 for s in e06]
    ious = [s["shadow_iou"] for s in e06]
    y_pos = np.arange(len(sweeps))
    ax2.barh(y_pos, sups, height=0.55, color="#2ca02c", alpha=0.85)
    for idx, (sx, sy) in enumerate(zip(sups, ious)):
        ax2.text(sx + 0.8, idx, f"{sx:.1f}% support (val IoU={sy:.5f})", va="center", fontsize=7.6)

    mem = ctx["memory_benchmark_2000x2000"]
    b1_ms = next((p["mean_ms"] for p in prof if p["variant"] == "B1_unet"), 0.0)
    b4_ms = next((p["mean_ms"] for p in prof if p["variant"] == "B4_soft_residual"), 0.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sweeps, fontsize=8.0)
    ax2.set_ylim(-0.6, len(sweeps) - 0.3)
    ax2.set_xlim(0, 68)
    ax2.set_title(
        f"E06 Height Sensitivity (2k RAM: {mem['streaming_peak_mib']:.1f} vs {mem['stacked_peak_mib']:.1f} MiB | "
        f"CPU: +{((b4_ms/max(1e-6,b1_ms))-1)*100:.1f}%)",
        fontsize=10.5,
    )
    ax2.set_xlabel("Mean Spatial Support (%) across Val Split")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    out_path = figures_dir / "fig3_support_height_and_efficiency.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_p1_isolation_and_diagnostics(eval_dir: Path, figures_dir: Path) -> Path:
    """Plot P1 geometry isolation (B3 vs matched threshold & negative controls) + B4 prior ablation."""
    p1 = _load_json(eval_dir / "p1_diagnostics.json")
    iso = p1["isolation_results"]
    b4_diag = p1["b4_diagnostics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    arms = [
        ("B1_unet", "B1 Baseline"),
        ("B1_recall_matched_threshold", "B1 Matched Recall"),
        ("B3_hard_geometry", "B3 Hard Geo (True)"),
        ("B3_wrong_azimuth", "B3 Wrong Az (180°)"),
        ("B3_shuffled_cloud", "B3 Shuffled Cloud"),
    ]
    x = np.arange(len(arms))
    w = 0.35
    val_cwr = [float(np.mean([entry["val"][a]["clear_water_retention"] * 100.0 for entry in iso])) for a, _ in arms]
    test_cwr = [float(np.mean([entry["test"][a]["clear_water_retention"] * 100.0 for entry in iso])) for a, _ in arms]

    ax1.bar(x - w / 2, val_cwr, w, label="Val 3-seed mean", color="#4c78a8")
    ax1.bar(x + w / 2, test_cwr, w, label="Locked Test 3-seed mean", color="#f58518")
    ax1.set_title("P1 Geometry Isolation: True Clear-Water Retention at Matched Recall")
    ax1.set_ylabel("True Clear-Water Retention (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arms], rotation=18, fontsize=8.3)
    ax1.set_ylim(0, 68)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.3, loc="upper right")

    seeds = [str(b["seed"]) for b in b4_diag]
    xs = np.arange(len(seeds))
    intact_ious = [b["b4_intact_test"]["shadow_iou"] for b in b4_diag]
    noprior_ious = [b["b4_prior_removed_test"]["shadow_iou"] for b in b4_diag]
    flips_b1 = [b["flipped_pred_fraction_vs_b1"] * 100.0 for b in b4_diag]
    mean_deltas = [b["mean_abs_delta_logit_on_active"] for b in b4_diag]

    ax2.bar(xs - 0.18, intact_ious, 0.34, label="B4 Intact (Test IoU)", color="#d62728")
    ax2.bar(xs + 0.18, noprior_ious, 0.34, label="B4 Prior Zeroed (Test IoU)", color="#7f7f7f")
    for i, (fl, md) in enumerate(zip(flips_b1, mean_deltas)):
        ax2.text(i, max(intact_ious[i], noprior_ious[i]) + 0.006, f"flip={fl:.2f}%\n|Δ|={md:.3f}", ha="center", fontsize=7.8)
    ax2.set_title("P1 B4 Diagnostics: Prior Removal Ablation & Residual Magnitude")
    ax2.set_xlabel("Random Seed (25% Label Budget, 509×509 Locked Test)")
    ax2.set_ylabel("Locked Test Shadow IoU")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"Seed {s}" for s in seeds])
    ax2.set_ylim(0.14, 0.31)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.3, loc="upper right")

    fig.tight_layout()
    out_path = figures_dir / "fig4_p1_isolation_and_diagnostics.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_sen2cor_scl_audit(eval_dir: Path, figures_dir: Path) -> Path:
    """Plot P0 Sen2Cor raw SCL histograms, 2k per-scene shadow miss breakdown, and aligned overlay."""
    import matplotlib.colors as mcolors

    b0_509_t = _load_json(eval_dir / "locked_test_509_b0.json")["results"][0]
    b0_2k_v = _load_json(eval_dir / "external_b0_2000_val.json")["results"][0]
    b0_2k_t = _load_json(eval_dir / "locked_test_2000_b0.json")["results"][0]

    def _agg_hist(res: dict[str, Any]) -> np.ndarray:
        vec = np.zeros(12, dtype=np.float64)
        for h in res.get("raw_scl_histograms", {}).values():
            for k, v in h.items():
                ik = int(k)
                if 0 <= ik < 12:
                    vec[ik] += float(v)
        tot = max(1.0, float(vec.sum()))
        return (vec / tot) * 100.0

    h509_t = _agg_hist(b0_509_t)
    h2k_v = _agg_hist(b0_2k_v)
    h2k_t = _agg_hist(b0_2k_t)

    overlay_dir = eval_dir / "scl_overlays"
    overlays = sorted(overlay_dir.glob("ROI_12416*sen2cor_overlay.npz")) if overlay_dir.exists() else []
    if not overlays and overlay_dir.exists():
        overlays = sorted(overlay_dir.glob("*sen2cor_overlay.npz"))

    if overlays:
        fig = plt.figure(figsize=(13.5, 8.0))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15])
        ax_hist = fig.add_subplot(gs[0, :2])
        ax_scene = fig.add_subplot(gs[0, 2])
    else:
        fig, (ax_hist, ax_scene) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    codes = np.arange(12)
    w = 0.26
    ax_hist.bar(codes - w, h509_t, w, label="509×509 Locked Test", color="#4c78a8")
    ax_hist.bar(codes, h2k_v, w, label="2,000×2,000 Val", color="#72b7b2")
    ax_hist.bar(codes + w, h2k_t, w, label="2,000×2,000 Locked Test", color="#e45756")
    ax_hist.set_title("P0 Sen2Cor Raw SCL Histograms (0,1=NoData/Sat->IGNORE, 3=Shadow, 8-10=Cloud)")
    ax_hist.set_xlabel("Native Sentinel-2 SCL Code")
    ax_hist.set_ylabel("Share of Valid Mask Pixels (%)")
    ax_hist.set_xticks(codes)
    ax_hist.set_xticklabels(["0\nND", "1\nSat", "2\nDk", "3\nShd", "4\nVeg", "5\nBare", "6\nWat", "7\nUncl", "8\nMdCl", "9\nHiCl", "10\nCir", "11\nSnw"], fontsize=7.8)
    ax_hist.grid(axis="y", alpha=0.25)
    ax_hist.legend(fontsize=8.2)

    per_sc = b0_2k_t.get("per_scene", [])
    rois = [s["roi_id"] for s in per_sc]
    sh_px = [s["scl_3_shadow_pixels"] / 1000.0 for s in per_sc]
    y_p = np.arange(len(rois))
    ax_scene.barh(y_p, sh_px, height=0.55, color="#e45756")
    for idx, (sc, pxk) in enumerate(zip(per_sc, sh_px)):
        ax_scene.text(pxk + 1.0, idx, f"{int(sc['scl_3_shadow_pixels']):,} px (IoU={sc['shadow_iou']:.3f})", va="center", fontsize=7.6)
    ax_scene.set_yticks(y_p)
    ax_scene.set_yticklabels(rois, fontsize=8.2)
    ax_scene.set_xlim(0, max(85.0, max(sh_px or [0.0]) * 1.9))
    ax_scene.set_title("2k Test Per-Scene SCL=3 Pixels (4/6 Zero)")
    ax_scene.set_xlabel("Predicted SCL=3 Pixels (Thousands)")
    ax_scene.grid(axis="x", alpha=0.25)

    if overlays:
        ov = np.load(overlays[0])
        rgb = ov["rgb"].astype(np.float32)
        lo, hi = np.percentile(rgb, [2, 98])
        rgb_vis = np.clip((rgb - lo) / max(1.0, hi - lo), 0.0, 1.0)
        lbl = ov["label"]
        scl_p = ov["scl_pred"]
        # Downsample 4x for crisp figure rendering (2000 -> 500)
        step = max(1, rgb_vis.shape[0] // 500)
        cmap_cls = mcolors.ListedColormap(["#2e7d32", "#ffffff", "#b3e5fc", "#6a1b9a"])
        norm_cls = mcolors.BoundaryNorm([0, 1, 2, 3, 4], cmap_cls.N)
        cmap_use = cmap_cls.copy()
        cmap_use.set_bad(color="#263238")

        ax_o1 = fig.add_subplot(gs[1, 0])
        ax_o2 = fig.add_subplot(gs[1, 1])
        ax_o3 = fig.add_subplot(gs[1, 2])
        scene_short = overlays[0].stem.split("__")[0]
        ax_o1.imshow(rgb_vis[::step, ::step])
        ax_o1.set_title(f"{scene_short} RGB (2,000×2,000)")
        ax_o2.imshow(np.ma.masked_where(lbl[::step, ::step] == 255, lbl[::step, ::step]), cmap=cmap_use, norm=norm_cls, interpolation="nearest")
        ax_o2.set_title(f"Ground Truth (Shadow={int(np.sum(lbl==3)):,} px)")
        ax_o3.imshow(np.ma.masked_where(scl_p[::step, ::step] == 255, scl_p[::step, ::step]), cmap=cmap_use, norm=norm_cls, interpolation="nearest")
        ax_o3.set_title(f"Sen2Cor SCL Mapped (Shadow={int(np.sum(scl_p==3)):,} px)")
        for ax_o in (ax_o1, ax_o2, ax_o3):
            ax_o.set_xticks([])
            ax_o.set_yticks([])

    fig.tight_layout()
    out_path = figures_dir / "fig5_sen2cor_scl_audit.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_fresh_holdout_and_step_size(eval_dir: Path, figures_dir: Path) -> Path:
    """Plot fresh 25-ROI confirmatory holdout (left) and E06 B3 height-step sensitivity (right)."""
    fh = _load_json(eval_dir / "fresh_holdout_25rois_eval.json")
    e06 = _load_json(eval_dir / "e06_height_sensitivity.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    arms = [
        ("B1_unet", "B1 U-Net"),
        ("B1_recall_matched_threshold", "B1 Matched"),
        ("B3_hard_geometry", "B3 Hard Geo"),
        ("B3_wrong_azimuth", "B3 Wrong Az"),
        ("B3_shuffled_cloud", "B3 Shuffled"),
        ("B4_soft_residual", "B4 Soft Res"),
    ]
    rows = fh["per_seed_results"]
    cwrs = [float(np.mean([(r[k]["clear_water_retention"] or 0.0) * 100.0 for r in rows])) for k, _ in arms]
    cwr_sd = [float(np.std([(r[k]["clear_water_retention"] or 0.0) * 100.0 for r in rows])) for k, _ in arms]
    ious = [float(np.mean([r[k]["shadow_iou"] for r in rows])) for k, _ in arms]

    x = np.arange(len(arms))
    bars = ax1.bar(x, cwrs, yerr=cwr_sd, capsize=4, color=["#1f77b4", "#6baed6", "#2ca02c", "#7f7f7f", "#bcbd22", "#d62728"])
    for b, iou in zip(bars, ious):
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 2.0, f"IoU={iou:.3f}", ha="center", fontsize=7.6)
    b0 = fh.get("b0_sen2cor_scl")
    if b0:
        ax1.set_title(f"Fresh {fh['audit_summary']['num_rois']}-ROI Holdout (3-Seed Mean; B0 Sen2Cor IoU={b0['shadow_iou']:.3f})")
    else:
        ax1.set_title(f"Fresh {fh['audit_summary']['num_rois']}-ROI Confirmatory Holdout")
    ax1.set_ylabel("True Clear-Water Retention (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arms], rotation=18, fontsize=8.3)
    ax1.set_ylim(0, max(65.0, max(cwrs) + 18.0))
    ax1.grid(axis="y", alpha=0.25)

    # Right: E06 step-size comparison (sparse 4pts -> 500m -> 250m -> 100m -> mean -> weighted)
    order = [
        ("sparse_0.5_8km_4pts_max", "4 pts (Sparse)"),
        ("default_0.5_8km_16pts_max", "500 m (16 pts)"),
        ("dense_0.5_8km_31pts_250m_max", "250 m (31 pts)"),
        ("fine_0.5_8km_76pts_100m_max", "100 m (76 pts)"),
        ("default_0.5_8km_16pts_mean", "500 m Mean"),
        ("default_0.5_8km_16pts_weighted", "500 m Weighted"),
    ]
    b4_map = {s["sweep"]: s for s in e06["sweeps"]}
    b3_map = {s["sweep"]: s for s in e06["b3_sweeps"]["sweeps"]}
    xs = np.arange(len(order))
    b3_vals = [b3_map[k]["shadow_iou"] for k, _ in order]
    b4_vals = [b4_map[k]["shadow_iou"] for k, _ in order]
    ax2.plot(xs, b3_vals, "-s", color="#2ca02c", linewidth=2.0, markersize=6, label="B3 Hard Geometry")
    ax2.plot(xs, b4_vals, "--^", color="#d62728", linewidth=1.8, markersize=6, label="B4 Soft Residual")
    for idx, val in enumerate(b3_vals):
        ax2.text(idx, val + 0.004, f"{val:.4f}", ha="center", fontsize=7.5, color="#1b5e20")
    ax2.set_title("E06 Height-Step Discretization: B3 Benefits from 100 m Grid")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in order], rotation=18, fontsize=8.0)
    ax2.set_ylabel("Validation Shadow IoU")
    ax2.set_ylim(0.24, 0.39)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5, loc="lower left")

    fig.tight_layout()
    out_path = figures_dir / "fig6_fresh_holdout_and_step_size.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures and stored pixel-budget tables.")
    parser.add_argument("--eval-dir", type=Path, default=Path("artifacts/cloudsen12_eval"))
    parser.add_argument("--figures-dir", type=Path, default=Path("artifacts/figures"))
    parser.add_argument("--skip-audit", action="store_true")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    generated = [
        str(plot_509_label_curves_and_water(args.eval_dir, args.figures_dir)),
        str(plot_context_window_oof(args.eval_dir, args.figures_dir)),
        str(plot_support_height_and_efficiency(args.eval_dir, args.figures_dir)),
    ]
    if (args.eval_dir / "p1_diagnostics.json").exists():
        generated.append(str(plot_p1_isolation_and_diagnostics(args.eval_dir, args.figures_dir)))
    if (args.eval_dir / "locked_test_2000_b0.json").exists():
        generated.append(str(plot_sen2cor_scl_audit(args.eval_dir, args.figures_dir)))
    if (args.eval_dir / "fresh_holdout_25rois_eval.json").exists() and (args.eval_dir / "e06_height_sensitivity.json").exists():
        generated.append(str(plot_fresh_holdout_and_step_size(args.eval_dir, args.figures_dir)))

    budget_summary: dict[str, Any] = {}
    if not args.skip_audit:
        from shadowsense.data.registry import get_git_revision

        m509 = Path("manifests/cloudsen12_l2a_manifest.parquet")
        m2k = Path("manifests/cloudsen12_l2a_2000_manifest.parquet")
        budget_summary["provenance"] = {
            "code_revision": get_git_revision(),
            "manifests": [str(p) for p in (m509, m2k) if p.exists()],
            "seed": 42,
        }
        if m509.exists():
            budget_summary["cloudsen12_509"] = audit_manifest(m509, db_path=None, verify_checksums=False)
        if m2k.exists():
            budget_summary["cloudsen12_2000"] = audit_manifest(m2k, db_path=None, verify_checksums=False)
        out_budget = args.eval_dir / "budget_counts.json"
        out_budget.write_text(json.dumps(budget_summary, indent=2), encoding="utf-8")
        generated.append(str(out_budget))

    print(json.dumps({"generated_artifacts": generated}, indent=2))


if __name__ == "__main__":
    main()
