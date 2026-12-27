"""Stream and ingest a curated CloudSEN12+ subset into local GeoTIFFs & manifest (§5)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from shadowsense.data.cloudsen12 import (
    extract_cloudsen12_patch_arrays,
    select_stratified_rois,
)
from shadowsense.data.loader import EXPECTED_BANDS, IGNORE, write_geotiff
from shadowsense.data.registry import (
    ExperimentRegistry,
    compute_file_sha256,
    save_manifest,
)

try:
    from scripts.audit import audit_manifest
except ModuleNotFoundError:
    from audit import audit_manifest


def _atomic_write_geotiff(path: Path, array: np.ndarray, **kwargs: Any) -> None:
    """Write GeoTIFF via a temporary file and atomic rename so aborted runs never corrupt cache."""
    tmp_path = path.with_name(f".{path.name}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    write_geotiff(tmp_path, array, **kwargs)
    os.replace(tmp_path, path)


def _ingest_one_record(
    rec: dict[str, Any],
    ds: Any,
    id_to_pos: dict[str, int],
    extra_ds: Any | None,
    extra_lookup: dict[str, int],
    img_dir: Path,
    lbl_dir: Path,
    wat_dir: Path,
    product: str,
    real_shape: int,
    include_water: bool,
    overwrite: bool,
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    patch_id = str(rec["tortilla:id"])
    roi_id = str(rec["roi_id"])
    split = str(rec["shadowsense_split"])
    acq_id = str(rec.get("s2_id") or patch_id)

    img_path = img_dir / f"{patch_id}.tif"
    lbl_path = lbl_dir / f"{patch_id}_mask.tif"
    wat_path = wat_dir / f"{patch_id}_water.tif"

    need_img = overwrite or (not img_path.exists())
    need_lbl = overwrite or (not lbl_path.exists())
    need_wat = include_water and (overwrite or (not wat_path.exists()))

    try:
        if need_img or need_lbl or need_wat:
            ds_idx = id_to_pos[patch_id]
            sample = ds.read(ds_idx)
            s2_uri = sample.read(0)
            lbl_uri = sample.read(1)

            with rasterio.open(s2_uri) as src:
                raw_img = src.read()
                crs = src.crs
                crop_h = int(real_shape) if (real_shape is not None and real_shape > 0) else src.height
                crop_w = int(real_shape) if (real_shape is not None and real_shape > 0) else src.width
                transform = src.window_transform(Window(0, 0, crop_w, crop_h))
                raw_nodata = src.nodata

            with rasterio.open(lbl_uri) as lsrc:
                raw_lbl = lsrc.read(1)

            raw_lc10 = None
            if need_wat and extra_ds is not None and patch_id in extra_lookup:
                ex_sample = extra_ds.read(extra_lookup[patch_id])
                lc_matches = ex_sample[ex_sample["tortilla:id"] == "lc10"]
                if not lc_matches.empty:
                    lc_uri = lc_matches.iloc[0].read()
                    with rasterio.open(lc_uri) as wsrc:
                        raw_lc10 = wsrc.read(1)

            six_band, clean_lbl, water_mask = extract_cloudsen12_patch_arrays(
                raw_image=raw_img,
                raw_label=raw_lbl,
                product=product,
                real_shape=real_shape,
                raw_nodata=raw_nodata,
                raw_lc10=raw_lc10,
            )

            if need_img:
                _atomic_write_geotiff(
                    img_path,
                    six_band,
                    crs=crs,
                    transform=transform,
                    nodata=raw_nodata if raw_nodata is not None else 65535,
                    descriptions=EXPECTED_BANDS,
                    compress="deflate",
                )
            if need_lbl and clean_lbl is not None:
                _atomic_write_geotiff(
                    lbl_path,
                    clean_lbl,
                    crs=crs,
                    transform=transform,
                    nodata=IGNORE,
                    descriptions=("label",),
                    compress="deflate",
                )
            if need_wat and water_mask is not None:
                _atomic_write_geotiff(
                    wat_path,
                    water_mask,
                    crs=crs,
                    transform=transform,
                    nodata=255,
                    descriptions=("water",),
                    compress="deflate",
                )

        with rasterio.open(img_path) as isrc:
            crs_str = str(isrc.crs) if isrc.crs is not None else ""
            transform_list = list(isrc.transform)[:6]
            shape_list = [int(isrc.count), int(isrc.height), int(isrc.width)]

        az_raw = rec.get("s2_mean_solar_azimuth_angle")
        zen_raw = rec.get("s2_mean_solar_zenith_angle")
        az = None if az_raw is None or pd.isna(az_raw) else float(az_raw)
        zen = None if zen_raw is None or pd.isna(zen_raw) else float(zen_raw)
        angles_valid = bool(
            az is not None
            and zen is not None
            and np.isfinite(az)
            and np.isfinite(zen)
            and (0.0 <= zen < 80.0)
        )

        row = {
            "patch_id": patch_id,
            "roi_id": roi_id,
            "acquisition_id": acq_id,
            "split": split,
            "label_type": str(rec.get("label_type", "high")),
            "image_uri": str(img_path.resolve()),
            "label_uri": str(lbl_path.resolve()),
            "water_mask_uri": str(wat_path.resolve()) if wat_path.exists() else None,
            "crs": crs_str,
            "transform": json.dumps(transform_list),
            "shape": json.dumps(shape_list),
            "sun_azimuth": az if angles_valid else np.nan,
            "sun_zenith": zen if angles_valid else np.nan,
            "sun_angle_valid": angles_valid,
            "sha256": compute_file_sha256(img_path),
        }
        return row, None
    except Exception as exc:
        return None, {"patch_id": patch_id, "error": str(exc)}


def ingest_cloudsen12(
    product: str = "l2a",
    output_dir: Path = Path("data_cache/cloudsen12_l2a"),
    manifest_path: Path = Path("manifests/cloudsen12_l2a_manifest.parquet"),
    db_path: Path = Path("artifacts/cloudsen12_registry.db"),
    max_train_rois: int | None = 60,
    max_val_rois: int | None = 20,
    max_test_rois: int | None = 20,
    label_types: tuple[str, ...] = ("high",),
    real_shape: int = 509,
    include_water: bool = True,
    workers: int = 8,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream selected CloudSEN12+ patches via tacoreader.v1 and build a verified manifest."""
    try:
        import tacoreader.v1 as tacoreader
    except ImportError as exc:
        raise RuntimeError(
            "CloudSEN12 ingestion requires 'tacoreader' and 'aiohttp'. "
            "Install with: uv pip install -e '.[ingest]'"
        ) from exc

    dataset_uri = f"tacofoundation:cloudsen12-{product.lower()}"
    ds = tacoreader.load(dataset_uri)

    extra_ds = None
    extra_lookup: dict[str, int] = {}
    if include_water:
        extra_ds = tacoreader.load("tacofoundation:cloudsen12-extra")
        extra_lookup = {
            str(tid): int(idx)
            for idx, tid in enumerate(extra_ds["tortilla:id"].tolist())
        }

    selected = select_stratified_rois(
        ds,
        max_train_rois=max_train_rois,
        max_val_rois=max_val_rois,
        max_test_rois=max_test_rois,
        label_types=label_types,
        real_proj_shape=real_shape,
        seed=seed,
    )

    id_to_pos = {str(tid): int(idx) for idx, tid in enumerate(ds["tortilla:id"].tolist())}

    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    wat_dir = output_dir / "water"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    if include_water:
        wat_dir.mkdir(parents=True, exist_ok=True)

    # Clean up any leftover temp files from interrupted runs
    for tmp in output_dir.rglob("*.tmp"):
        tmp.unlink(missing_ok=True)

    rows: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    records = selected.to_dict(orient="records")

    max_workers = max(1, int(workers))
    if max_workers == 1:
        for rec in tqdm(records, total=len(records), desc=f"Ingesting {dataset_uri}"):
            row, err = _ingest_one_record(
                rec, ds, id_to_pos, extra_ds, extra_lookup,
                img_dir, lbl_dir, wat_dir, product, real_shape, include_water, overwrite,
            )
            if row is not None:
                rows.append(row)
            if err is not None:
                skipped_errors.append(err)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _ingest_one_record,
                    rec, ds, id_to_pos, extra_ds, extra_lookup,
                    img_dir, lbl_dir, wat_dir, product, real_shape, include_water, overwrite,
                )
                for rec in records
            ]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Ingesting {dataset_uri}"):
                row, err = fut.result()
                if row is not None:
                    rows.append(row)
                if err is not None:
                    skipped_errors.append(err)

    if not rows:
        raise RuntimeError(f"Ingestion produced zero valid patches. Errors: {skipped_errors[:5]}")

    # Deterministic ordering regardless of thread completion order
    manifest_df = pd.DataFrame(rows).sort_values(by=["split", "roi_id", "patch_id"]).reset_index(drop=True)
    save_manifest(manifest_df, manifest_path, verify=True)

    if db_path is not None:
        ExperimentRegistry(db_path).sync_manifest(manifest_df)
    audit_summary = audit_manifest(manifest_path, db_path=db_path, verify_checksums=True)
    audit_summary["dataset_uri"] = dataset_uri
    audit_summary["manifest_path"] = str(manifest_path)
    audit_summary["skipped_errors"] = skipped_errors
    return audit_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a curated CloudSEN12+ subset into ShadowSense.")
    parser.add_argument("--product", type=str, default="l2a", choices=["l2a", "l1c"])
    parser.add_argument("--output-dir", type=Path, default=Path("data_cache/cloudsen12_l2a"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/cloudsen12_l2a_manifest.parquet"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/cloudsen12_registry.db"))
    parser.add_argument("--max-train-rois", type=int, default=60)
    parser.add_argument("--max-val-rois", type=int, default=20)
    parser.add_argument("--max-test-rois", type=int, default=20)
    parser.add_argument("--label-types", type=str, nargs="+", default=["high"])
    parser.add_argument("--real-shape", type=int, default=509)
    parser.add_argument("--no-water", action="store_true", help="Skip fetching lc10 water masks from cloudsen12-extra.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = ingest_cloudsen12(
        product=args.product,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        db_path=args.db,
        max_train_rois=None if args.max_train_rois < 0 else args.max_train_rois,
        max_val_rois=None if args.max_val_rois < 0 else args.max_val_rois,
        max_test_rois=None if args.max_test_rois < 0 else args.max_test_rois,
        label_types=tuple(args.label_types),
        real_shape=args.real_shape,
        include_water=not args.no_water,
        workers=args.workers,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
