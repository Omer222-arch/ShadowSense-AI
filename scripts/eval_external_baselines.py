"""Evaluate external B0 references (Sen2Cor SCL & UNetMobV2-v2) from cloudsen12-extra (§3, Review p.8)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

from shadowsense.data.loader import CLEAR, IGNORE, SHADOW, THICK_CLOUD, THIN_CLOUD, load_patch, read_geotiff
from shadowsense.data.registry import load_manifest
from shadowsense.evaluation.bootstrap import roi_bootstrap_ci
from shadowsense.evaluation.metrics import ConfusionAccumulator


def map_sen2cor_scl_to_shadowsense(scl: np.ndarray) -> np.ndarray:
    """Map Sentinel-2 L2A SCL codes to ShadowSense classes (0=clear,1=thick,2=thin,3=shadow,255=ignore).

    ESA Sen2Cor SCL codes:
        0, 1: No Data / Saturated -> CLEAR (0) on valid pixels (masking handled by sample.valid_mask)
        3: Cloud Shadows -> SHADOW (3)
        8, 9: Cloud Medium/High Prob -> THICK_CLOUD (1)
        10: Thin Cirrus -> THIN_CLOUD (2)
        2, 4, 5, 6, 7, 11: Dark/Veg/Soil/Water/Unclassified/Snow -> CLEAR (0)
    """
    arr = np.asarray(scl)
    out = np.full(arr.shape, CLEAR, dtype=np.uint8)
    out[arr == 3] = SHADOW
    out[(arr == 8) | (arr == 9)] = THICK_CLOUD
    out[arr == 10] = THIN_CLOUD
    return out


def evaluate_external_on_manifest(
    manifest_path: Path,
    split: str = "val",
    workers: int = 8,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream Sen2Cor SCL and UNetMobV2-v2 from cloudsen12-extra and score against manifest labels."""
    import tacoreader.v1 as tacoreader

    df = load_manifest(manifest_path, verify=True)
    sub = df[df["split"] == split].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No rows for split={split!r} in {manifest_path}")

    extra = tacoreader.load("tacofoundation:cloudsen12-extra")
    extra_lookup = {str(tid): int(i) for i, tid in enumerate(extra["tortilla:id"].tolist())}

    acc_sen2cor = ConfusionAccumulator()
    acc_unetmob = ConfusionAccumulator()
    missing: list[str] = []

    def _fetch_one(row: dict[str, Any]) -> tuple[str, str, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        pid = str(row["patch_id"])
        roi_id = str(row["roi_id"])
        sample = load_patch(row["image_uri"], row["label_uri"], patch_id=pid, roi_id=roi_id)
        assert sample.label is not None
        H, W = sample.label.shape

        water_mask = None
        w_uri = row.get("water_mask_uri")
        if w_uri and not pd.isna(w_uri) and Path(str(w_uri)).exists():
            w_arr, _ = read_geotiff(str(w_uri))
            water_mask = w_arr[0] == 1

        if pid not in extra_lookup:
            return pid, roi_id, sample.label, water_mask, None, None

        ex_s = extra.read(extra_lookup[pid])
        scl_pred = None
        mob_pred = None

        scl_m = ex_s[ex_s["tortilla:id"] == "cloudmask_sen2cor"]
        if not scl_m.empty:
            with rasterio.open(scl_m.iloc[0].read()) as src:
                scl_raw = src.read(1)[:H, :W]
            scl_pred = map_sen2cor_scl_to_shadowsense(scl_raw)
            scl_pred[~sample.valid_mask] = IGNORE

        mob_m = ex_s[ex_s["tortilla:id"] == "cloudmask_unetmobv2_v2"]
        if not mob_m.empty:
            with rasterio.open(mob_m.iloc[0].read()) as src:
                mob_raw = src.read(1)[:H, :W].astype(np.uint8)
            mob_pred = np.where(sample.valid_mask, mob_raw, IGNORE).astype(np.uint8)

        return pid, roi_id, sample.label, water_mask, scl_pred, mob_pred

    records = sub.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_fetch_one, r) for r in records]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Evaluating B0 ({split})"):
            pid, roi_id, label, water_mask, scl_pred, mob_pred = fut.result()
            if scl_pred is not None:
                acc_sen2cor.update(scl_pred, label, roi_id=roi_id, water_mask=water_mask)
            else:
                missing.append(f"{pid}:sen2cor")
            if mob_pred is not None:
                acc_unetmob.update(mob_pred, label, roi_id=roi_id, water_mask=water_mask)
            else:
                missing.append(f"{pid}:unetmobv2_v2")

    res_sen2cor = {
        "model": "B0_sen2cor_scl",
        "note": "Operational Sentinel-2 L2A SCL (zero CloudSEN12 training leakage)",
        "split": split,
        **acc_sen2cor.compute(),
        **{
            f"iou_boot_{k}": v
            for k, v in roi_bootstrap_ci(acc_sen2cor.roi_confusions, n_bootstrap=n_bootstrap, seed=seed).items()
            if k in {"ci_low", "ci_high", "n_rois"}
        },
    }
    res_unetmob = {
        "model": "external_unetmobv2_v2",
        "note": "Pretrained CloudSEN12+ benchmark model (shares CloudSEN12+ training geography; reference only)",
        "split": split,
        **acc_unetmob.compute(),
        **{
            f"iou_boot_{k}": v
            for k, v in roi_bootstrap_ci(acc_unetmob.roi_confusions, n_bootstrap=n_bootstrap, seed=seed).items()
            if k in {"ci_low", "ci_high", "n_rois"}
        },
    }
    return {
        "manifest": str(manifest_path),
        "split": split,
        "missing": missing,
        "results": [res_sen2cor, res_unetmob],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate B0 Sen2Cor and UNetMobV2-v2 on a manifest split.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/external_b0_val.json"))
    args = parser.parse_args()

    payload = evaluate_external_on_manifest(args.manifest, split=args.split, workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
