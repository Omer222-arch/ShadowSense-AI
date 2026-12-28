"""Dataset audit, manifest verification, and synthetic smoke dataset generator (§5, §10)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from shadowsense.data.loader import (
    CLEAR,
    EXPECTED_BANDS,
    IGNORE,
    SHADOW,
    THICK_CLOUD,
    THIN_CLOUD,
    load_patch,
    read_geotiff,
    write_geotiff,
)
from shadowsense.data.registry import (
    ExperimentRegistry,
    compute_file_sha256,
    compute_manifest_digest,
    load_manifest,
    nested_train_groups,
    save_manifest,
    verify_split_integrity,
)
from shadowsense.geometry.projection import compute_displacement_pixels, shift


def generate_smoke_dataset(
    output_dir: Path,
    manifest_path: Path,
    db_path: Path,
    seed: int = 42,
    size: int = 128,
) -> pd.DataFrame:
    """Create a physically consistent synthetic Sentinel-2 smoke dataset with ROI splits."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    wat_dir = output_dir / "water"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    wat_dir.mkdir(parents=True, exist_ok=True)

    # 8 ROIs: 4 train, 2 val, 2 test (each with 2 patches)
    roi_specs = [
        ("roi_tr_01", "train", 35.0, 42.0, True),
        ("roi_tr_02", "train", 130.0, 38.0, True),
        ("roi_tr_03", "train", 220.0, 48.0, True),
        ("roi_tr_04", "train", 310.0, 30.0, True),
        ("roi_va_01", "val", 60.0, 45.0, True),
        ("roi_va_02", "val", 185.0, 50.0, True),
        ("roi_te_01", "test", 45.0, 40.0, True),
        ("roi_te_02", "test", 270.0, 52.0, False),  # Second patch tests missing solar metadata
    ]

    crs = CRS.from_epsg(32632)
    rows: list[dict] = []

    for roi_idx, (roi_id, split, base_az, base_zen, valid_angles) in enumerate(roi_specs):
        for p_idx in range(2):
            transform = from_origin(500000.0 + roi_idx * 10000.0 + p_idx * 2000.0, 5000000.0, 10.0, 10.0)
            patch_id = f"{roi_id}_p{p_idx:02d}"
            az = float((base_az + p_idx * 10.0) % 360.0)
            zen = float(base_zen + p_idx * 2.0)

            # Base clear land reflectance (scaled ~0..10000)
            img = np.zeros((6, size, size), dtype=np.float32)
            # B02, B03, B04, B08, B11, B12
            land_means = [600.0, 800.0, 700.0, 2800.0, 1800.0, 1100.0]
            for b, m in enumerate(land_means):
                img[b] = m + rng.normal(0.0, 40.0, size=(size, size))

            # Dark water pond (low NIR/SWIR, no shadow label) to test water false positives
            water_mask = np.zeros((size, size), dtype=np.uint8)
            wy, wx = size // 4, (3 * size) // 4
            yy, xx = np.ogrid[:size, :size]
            in_water = (yy - wy) ** 2 + (xx - wx) ** 2 <= (size // 8) ** 2
            water_mask[in_water] = 1
            for b, wm in enumerate([450.0, 400.0, 320.0, 180.0, 120.0, 90.0]):
                img[b, in_water] = wm + rng.normal(0.0, 15.0, size=int(in_water.sum()))

            # Synthetic cloud mask (thick + thin halo)
            cy = int(rng.integers(size // 5, size // 2))
            cx = int(rng.integers(size // 5, size // 2))
            rad = int(rng.integers(8, 15))
            dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
            thick = dist2 <= rad ** 2
            thin = (dist2 > rad ** 2) & (dist2 <= (rad + 4) ** 2)
            cloud_binary = (thick | thin).astype(np.float32)

            # Cast physically consistent shadow at h = 300 m (or 250 m) so shadow stays inside 128px patch
            h_m = 250.0 if size <= 128 else 1500.0
            dr, dc = compute_displacement_pixels(az, zen, height_m=h_m, pixel_m=10.0)
            shadow_binary = shift(cloud_binary, dr, dc) > 0.5
            # Cloud occludes shadow underneath
            shadow_binary = shadow_binary & (~(thick | thin))

            # Apply cloud spectral signature (bright across all bands)
            for b in range(6):
                img[b, thin] = 3600.0 + rng.normal(0.0, 80.0, size=int(thin.sum()))
                img[b, thick] = 7200.0 + rng.normal(0.0, 120.0, size=int(thick.sum()))

            # Apply shadow spectral signature (darker visible + attenuated NIR, distinct from water)
            for b, mult in enumerate([0.45, 0.42, 0.40, 0.35, 0.45, 0.45]):
                img[b, shadow_binary] *= mult

            # Add small nodata border strip on one edge
            nodata_val = -9999.0
            img[:, :2, :] = nodata_val
            img = np.clip(img, 0.0, 10000.0)
            img[:, :2, :] = nodata_val

            label = np.full((size, size), CLEAR, dtype=np.uint8)
            label[shadow_binary] = SHADOW
            label[thin] = THIN_CLOUD
            label[thick] = THICK_CLOUD
            label[:2, :] = IGNORE

            img_path = img_dir / f"{patch_id}.tif"
            lbl_path = lbl_dir / f"{patch_id}_mask.tif"
            wat_path = wat_dir / f"{patch_id}_water.tif"

            write_geotiff(
                img_path, img, crs=crs, transform=transform, nodata=nodata_val, descriptions=EXPECTED_BANDS
            )
            write_geotiff(lbl_path, label, crs=crs, transform=transform, nodata=IGNORE, descriptions=("label",))
            write_geotiff(wat_path, water_mask, crs=crs, transform=transform, nodata=255, descriptions=("water",))

            use_angles = valid_angles or (p_idx == 0)
            rows.append(
                {
                    "patch_id": patch_id,
                    "roi_id": roi_id,
                    "acquisition_id": f"acq_{roi_id}_{p_idx}",
                    "split": split,
                    "image_uri": str(img_path.resolve()),
                    "label_uri": str(lbl_path.resolve()),
                    "water_mask_uri": str(wat_path.resolve()),
                    "crs": str(crs),
                    "transform": json.dumps(list(transform)[:6]),
                    "shape": json.dumps([6, size, size]),
                    "sun_azimuth": az if use_angles else np.nan,
                    "sun_zenith": zen if use_angles else np.nan,
                    "sun_angle_valid": bool(use_angles),
                    "sha256": compute_file_sha256(img_path),
                }
            )

    df = pd.DataFrame(rows)
    save_manifest(df, manifest_path, verify=True)
    reg = ExperimentRegistry(db_path)
    reg.sync_manifest(df)
    return df


def _row_bbox(row: Any) -> tuple[float, float, float, float]:
    tf = json.loads(row.transform) if isinstance(row.transform, str) else list(row.transform)
    shp = json.loads(row.shape) if isinstance(row.shape, str) else list(row.shape)
    H, W = int(shp[-2]), int(shp[-1])
    x0, y0 = float(tf[2]), float(tf[5])
    x1, y1 = x0 + float(tf[0]) * W, y0 + float(tf[4]) * H
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def audit_manifest(
    manifest_path: Path,
    db_path: Path | None = None,
    verify_checksums: bool = True,
    seed: int = 42,
    require_acquisition_id: bool = False,
) -> dict:
    """Audit manifest invariants, spatial intersections, raster readability, and pixel budgets."""
    df = load_manifest(manifest_path, verify=True)
    verify_split_integrity(df, require_acquisition_id=require_acquisition_id)

    class_counts = {CLEAR: 0, THICK_CLOUD: 0, THIN_CLOUD: 0, SHADOW: 0, IGNORE: 0}
    missing_angles = 0
    per_patch_counts: dict[str, dict[str, int]] = {}
    bboxes_by_split: dict[str, list[tuple[str, str, tuple[float, float, float, float]]]] = {}

    for row in df.itertuples(index=False):
        if verify_checksums:
            actual_sha = compute_file_sha256(row.image_uri)
            if actual_sha != str(row.sha256).lower():
                raise ValueError(f"Checksum mismatch for {row.patch_id}: expected {row.sha256}, got {actual_sha}")

        sample = load_patch(
            image_uri=row.image_uri,
            label_uri=row.label_uri,
            patch_id=str(row.patch_id),
            roi_id=str(row.roi_id),
            sun_azimuth=None if pd.isna(row.sun_azimuth) else float(row.sun_azimuth),
            sun_zenith=None if pd.isna(row.sun_zenith) else float(row.sun_zenith),
            sun_angle_valid=bool(row.sun_angle_valid),
        )
        if not sample.sun_angle_valid:
            missing_angles += 1

        patch_valid = 0
        patch_shadow = 0
        if sample.label is not None:
            for code in class_counts:
                class_counts[code] += int(np.sum(sample.label == code))
            patch_valid = int(np.sum(sample.label != IGNORE))
            patch_shadow = int(np.sum(sample.label == SHADOW))

        patch_water = 0
        w_uri = getattr(row, "water_mask_uri", None)
        if w_uri and not pd.isna(w_uri) and Path(str(w_uri)).exists():
            w_arr, _ = read_geotiff(str(w_uri))
            patch_water = int(np.sum(w_arr[0] == 1))

        per_patch_counts[str(row.patch_id)] = {
            "valid_pixels": patch_valid,
            "shadow_pixels": patch_shadow,
            "water_pixels": patch_water,
        }
        bboxes_by_split.setdefault(str(row.split), []).append(
            (str(row.patch_id), str(row.crs), _row_bbox(row))
        )

    # Cross-split spatial footprint / identical (crs, transform, shape) check (Review p.3)
    spatial_keys = (
        df["crs"].astype(str) + "|" + df["transform"].astype(str) + "|" + df["shape"].astype(str)
    )
    spatial_splits = df.assign(_sp=spatial_keys).groupby("_sp")["split"].nunique()
    leaking_footprints = spatial_splits[spatial_splits > 1].index.tolist()
    if leaking_footprints:
        raise ValueError(
            f"Identical spatial footprint (crs|transform|shape) found across splits: {leaking_footprints[:3]}"
        )

    # Cross-split bounding-box intersection check in common WGS84 CRS (P0 Data contract, Audit p.5)
    wgs84_bboxes_by_split: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = {}
    for s_name, entries in bboxes_by_split.items():
        wgs84_list: list[tuple[str, tuple[float, float, float, float]]] = []
        for pid, crs_str, bbox in entries:
            try:
                crs_obj = CRS.from_user_input(crs_str)
                wgs_bbox = transform_bounds(crs_obj, CRS.from_epsg(4326), *bbox)
                wgs84_list.append((pid, wgs_bbox))
            except Exception:
                wgs84_list.append((pid, bbox))
        wgs84_bboxes_by_split[s_name] = wgs84_list

    split_names = sorted(wgs84_bboxes_by_split.keys())
    for i, s_a in enumerate(split_names):
        for s_b in split_names[i + 1 :]:
            for pid_a, (ax0, ay0, ax1, ay1) in wgs84_bboxes_by_split[s_a]:
                for pid_b, (bx0, by0, bx1, by1) in wgs84_bboxes_by_split[s_b]:
                    if (min(ax1, bx1) > max(ax0, bx0)) and (min(ay1, by1) > max(ay0, by0)):
                        raise ValueError(
                            f"Cross-split spatial footprint intersection detected between "
                            f"{pid_a} ({s_a}) and {pid_b} ({s_b}) in common WGS84 frame"
                        )

    per_split_counts: dict[str, dict[str, int]] = {}
    for split_name, sub_df in df.groupby("split"):
        pids = sub_df["patch_id"].astype(str).tolist()
        per_split_counts[str(split_name)] = {
            "rois": int(sub_df["roi_id"].nunique()),
            "patches": len(pids),
            "valid_pixels": sum(per_patch_counts[p]["valid_pixels"] for p in pids),
            "shadow_pixels": sum(per_patch_counts[p]["shadow_pixels"] for p in pids),
            "water_pixels": sum(per_patch_counts[p]["water_pixels"] for p in pids),
        }

    nested_budgets: dict[str, dict[str, Any]] = {}
    if "train" in df["split"].values:
        for frac in (0.10, 0.25, 0.50, 1.0):
            sel_ids = nested_train_groups(df, fraction=frac, seed=seed)
            sub_df = df[df["patch_id"].astype(str).isin(sel_ids)]
            nested_budgets[f"{int(round(frac * 100))}%"] = {
                "fraction": frac,
                "rois": int(sub_df["roi_id"].nunique()),
                "patches": len(sel_ids),
                "valid_pixels": sum(per_patch_counts[p]["valid_pixels"] for p in sel_ids),
                "shadow_pixels": sum(per_patch_counts[p]["shadow_pixels"] for p in sel_ids),
                "water_pixels": sum(per_patch_counts[p]["water_pixels"] for p in sel_ids),
            }

    if db_path is not None:
        reg = ExperimentRegistry(db_path)
        reg.sync_manifest(df)

    first_row = next(df.itertuples(index=False))
    first_bbox = _row_bbox(first_row)
    try:
        first_wgs = list(transform_bounds(CRS.from_user_input(str(first_row.crs)), CRS.from_epsg(4326), *first_bbox))
    except Exception:
        first_wgs = list(first_bbox)

    return {
        "num_patches": len(df),
        "num_rois": int(df["roi_id"].nunique()),
        "splits": df["split"].value_counts().to_dict(),
        "manifest_digest": compute_manifest_digest(df),
        "has_nonnull_acquisition_ids": bool(
            "acquisition_id" in df.columns and not df["acquisition_id"].isna().any()
        ),
        "coordinate_alignment": {
            "sample_patch_id": str(first_row.patch_id),
            "crs": str(first_row.crs),
            "transform": json.loads(first_row.transform) if isinstance(first_row.transform, str) else list(first_row.transform),
            "shape": json.loads(first_row.shape) if isinstance(first_row.shape, str) else list(first_row.shape),
            "wgs84_bounds": first_wgs,
        },
        "missing_or_invalid_angles": missing_angles,
        "valid_angle_rate": float((len(df) - missing_angles) / max(1, len(df))),
        "class_pixel_counts": {str(k): v for k, v in class_counts.items()},
        "per_split_counts": per_split_counts,
        "nested_train_budgets": nested_budgets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit CloudSEN12 manifest or generate smoke data.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/smoke_manifest.parquet"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/registry.db"))
    parser.add_argument("--generate-smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("data_cache/smoke"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-acquisition-id", action="store_true")
    args = parser.parse_args()

    if args.generate_smoke:
        generate_smoke_dataset(
            output_dir=args.output_dir,
            manifest_path=args.manifest,
            db_path=args.db,
            seed=args.seed,
            size=args.size,
        )

    summary = audit_manifest(args.manifest, db_path=args.db, require_acquisition_id=args.require_acquisition_id)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
