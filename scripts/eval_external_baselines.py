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
from shadowsense.data.registry import collect_run_provenance, load_manifest
from shadowsense.evaluation.bootstrap import roi_bootstrap_ci
from shadowsense.evaluation.metrics import ConfusionAccumulator


def map_sen2cor_scl_to_shadowsense(scl: np.ndarray) -> np.ndarray:
    """Map native Sentinel-2 L2A SCL codes to ShadowSense classes (0=clear,1=thick,2=thin,3=shadow,255=ignore).

    ESA Sen2Cor SCL codes (Sentinel Hub / SNAP standard):
        0: No Data -> IGNORE (255)
        1: Saturated or Defective -> IGNORE (255)
        3: Cloud Shadows -> SHADOW (3)
        8, 9: Cloud Medium/High Prob -> THICK_CLOUD (1)
        10: Thin Cirrus -> THIN_CLOUD (2)
        2, 4, 5, 6, 7, 11: Dark/Veg/Soil/Water/Unclassified/Snow -> CLEAR (0)
    """
    arr = np.asarray(scl)
    out = np.full(arr.shape, CLEAR, dtype=np.uint8)
    out[(arr == 0) | (arr == 1)] = IGNORE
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
    save_overlay_dir: Path | None = None,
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
    sen2cor_histograms: dict[str, dict[str, int]] = {}
    sen2cor_per_scene: list[dict[str, Any]] = []

    def _fetch_one(row: dict[str, Any]) -> tuple[str, str, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, int] | None]:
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
            return pid, roi_id, sample.label, water_mask, None, None, None

        ex_s = extra.read(extra_lookup[pid])
        scl_pred = None
        mob_pred = None
        scl_hist = None

        scl_m = ex_s[ex_s["tortilla:id"] == "cloudmask_sen2cor"]
        if not scl_m.empty:
            with rasterio.open(scl_m.iloc[0].read()) as src:
                scl_raw = src.read(1)[:H, :W]
            u_vals, u_cnts = np.unique(scl_raw[sample.valid_mask], return_counts=True)
            scl_hist = {str(int(k)): int(v) for k, v in zip(u_vals, u_cnts)}
            scl_pred = map_sen2cor_scl_to_shadowsense(scl_raw)
            scl_pred[~sample.valid_mask] = IGNORE
            if save_overlay_dir is not None:
                save_overlay_dir.mkdir(parents=True, exist_ok=True)
                rgb = np.stack([sample.image[2], sample.image[1], sample.image[0]], axis=-1)
                np.savez_compressed(
                    save_overlay_dir / f"{pid}_sen2cor_overlay.npz",
                    rgb=rgb.astype(np.float32),
                    label=sample.label.astype(np.uint8),
                    scl_pred=scl_pred.astype(np.uint8),
                    scl_raw=scl_raw.astype(np.uint8),
                )

        mob_m = ex_s[ex_s["tortilla:id"] == "cloudmask_unetmobv2_v2"]
        if not mob_m.empty:
            with rasterio.open(mob_m.iloc[0].read()) as src:
                mob_raw = src.read(1)[:H, :W].astype(np.uint8)
            mob_pred = np.where(sample.valid_mask, mob_raw, IGNORE).astype(np.uint8)

        return pid, roi_id, sample.label, water_mask, scl_pred, mob_pred, scl_hist

    records = sub.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_fetch_one, r) for r in records]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Evaluating B0 ({split})"):
            pid, roi_id, label, water_mask, scl_pred, mob_pred, scl_hist = fut.result()
            if scl_pred is not None:
                acc_sen2cor.update(scl_pred, label, roi_id=roi_id, water_mask=water_mask)
                if scl_hist is not None:
                    sen2cor_histograms[pid] = scl_hist
                scene_acc = ConfusionAccumulator()
                scene_acc.update(scl_pred, label, roi_id=roi_id, water_mask=water_mask)
                sm = scene_acc.compute()
                sen2cor_per_scene.append(
                    {
                        "patch_id": pid,
                        "roi_id": roi_id,
                        "shadow_iou": sm["shadow_iou"],
                        "shadow_recall": sm["shadow_recall"],
                        "clear_water_retention": sm["clear_water_retention"],
                        "invalid_predictions": sm["invalid_predictions"],
                        "scl_interior_0_or_1": int((scl_hist or {}).get("0", 0) + (scl_hist or {}).get("1", 0)),
                        "scl_3_shadow_pixels": int((scl_hist or {}).get("3", 0)),
                    }
                )
            else:
                missing.append(f"{pid}:sen2cor")
            if mob_pred is not None:
                acc_unetmob.update(mob_pred, label, roi_id=roi_id, water_mask=water_mask)
            else:
                missing.append(f"{pid}:unetmobv2_v2")

    res_sen2cor = {
        "model": "B0_sen2cor_scl",
        "note": "Operational Sentinel-2 L2A native SCL (0,1->IGNORE, 3->SHADOW, 8|9->THICK, 10->THIN)",
        "split": split,
        **acc_sen2cor.compute(),
        **{
            f"iou_boot_{k}": v
            for k, v in roi_bootstrap_ci(acc_sen2cor.roi_confusions, n_bootstrap=n_bootstrap, seed=seed).items()
            if k in {"ci_low", "ci_high", "n_rois"}
        },
        "confusion_matrices": acc_sen2cor.to_confusion_dict(),
        "per_scene": sorted(sen2cor_per_scene, key=lambda x: x["patch_id"]),
        "raw_scl_histograms": sen2cor_histograms,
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
        "confusion_matrices": acc_unetmob.to_confusion_dict(),
    }
    return {
        "provenance": collect_run_provenance(
            manifest_path,
            df,
            transforms=["map_sen2cor_scl_to_shadowsense(0,1->IGNORE, 3->SHADOW, 8|9->THICK, 10->THIN)"],
            seed=seed,
        ),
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
    parser.add_argument("--save-overlay-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/external_b0_val.json"))
    args = parser.parse_args()

    payload = evaluate_external_on_manifest(
        args.manifest, split=args.split, workers=args.workers, save_overlay_dir=args.save_overlay_dir
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
