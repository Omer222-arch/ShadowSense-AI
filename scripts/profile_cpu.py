

















































































































































































































































































































































































































































































"""CPU inference latency & memory profiling for E09 (§9.1)."""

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

from shadowsense.data.loader import load_patch, normalize_bands
from shadowsense.data.registry import load_manifest
from shadowsense.inference import load_model_from_checkpoint


def profile_checkpoint(
    checkpoint_path: Path,
    manifest_df: pd.DataFrame,
    split: str = "val",
    max_patches: int = 10,
    warmup: int = 2,
) -> dict[str, Any]:
    """Measure CPU forward-pass latency (ms/patch) and peak Python allocation delta."""
    sub = manifest_df[manifest_df["split"] == split].head(max_patches).reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No patches found for split={split!r}")

    model, payload = load_model_from_checkpoint(checkpoint_path, device="cpu")
    norm_stats = payload.get("norm_stats", {})
    mean = norm_stats.get("mean")
    std = norm_stats.get("std")
    scale = float(norm_stats.get("radiometric_scale", 10000.0))

    inputs: list[tuple[torch.Tensor, list[float | None], list[float | None]]] = []
    for row in sub.itertuples(index=False):
        sample = load_patch(
            image_uri=row.image_uri,
            label_uri=None,
            patch_id=str(row.patch_id),
            roi_id=str(row.roi_id),
            sun_azimuth=None if pd.isna(row.sun_azimuth) else float(row.sun_azimuth),
            sun_zenith=None if pd.isna(row.sun_zenith) else float(row.sun_zenith),
            sun_angle_valid=bool(row.sun_angle_valid),
        )
        norm_img = normalize_bands(
            sample.image,
            mean=mean,
            std=std,
            radiometric_scale=scale,
            valid_mask=sample.valid_mask,
        )
        t = torch.from_numpy(norm_img).unsqueeze(0)
        az = [sample.sun_azimuth] if sample.sun_angle_valid else [None]
        zen = [sample.sun_zenith] if sample.sun_angle_valid else [None]
        inputs.append((t, az, zen))

    with torch.no_grad():
        for i in range(min(warmup, len(inputs))):
            t, az, zen = inputs[i]
            _ = model(t, sun_azimuth=az, sun_zenith=zen)

        tracemalloc.start()
        latencies_ms: list[float] = []
        for t, az, zen in inputs:
            t0 = time.perf_counter()
            _ = model(t, sun_azimuth=az, sun_zenith=zen)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    arr = np.asarray(latencies_ms, dtype=np.float64)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "run_name": checkpoint_path.parent.name,
        "variant": model.variant,
        "num_params": int(total_params),
        "n_patches": len(inputs),
        "patch_shape": list(inputs[0][0].shape[1:]),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "peak_py_alloc_mb": float(peak_bytes / (1024.0 * 1024.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile CPU inference latency & memory (E09).")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--max-patches", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/cpu_profile.json"))
    args = parser.parse_args()

    df = load_manifest(args.manifest, verify=False)
    ckpts: list[Path] = []
    for p in args.checkpoints:
        if p.is_dir():
            ckpts.extend(sorted(p.rglob("best.pt")))
        else:
            ckpts.append(p)

    results = [
        profile_checkpoint(ckpt, df, split=args.split, max_patches=args.max_patches)
        for ckpt in ckpts
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"profiles": results}, indent=2), encoding="utf-8")
    print(json.dumps({"profiles": results}, indent=2))


if __name__ == "__main__":
    main()
