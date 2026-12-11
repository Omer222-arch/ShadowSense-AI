"""GeoTIFF loader, band alignment, radiometric normalization, and label validation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

CLEAR = 0
THICK_CLOUD = 1
THIN_CLOUD = 2
SHADOW = 3
IGNORE = 255
VALID_LABEL_CODES = frozenset({CLEAR, THICK_CLOUD, THIN_CLOUD, SHADOW, IGNORE})

EXPECTED_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08", "B11", "B12")
BAND_ALIASES: dict[str, str] = {
    "B2": "B02",
    "B02": "B02",
    "BLUE": "B02",
    "B3": "B03",
    "B03": "B03",
    "GREEN": "B03",
    "B4": "B04",
    "B04": "B04",
    "RED": "B04",
    "B8": "B08",
    "B08": "B08",
    "NIR": "B08",
    "B11": "B11",
    "SWIR1": "B11",
    "B12": "B12",
    "SWIR2": "B12",
}


@dataclass(frozen=True)
class RasterMetadata:
    """Spatial metadata for a GeoTIFF raster."""

    crs: CRS | None
    transform: Affine
    shape: tuple[int, ...]
    nodata: float | int | None
    dtype: str
    descriptions: tuple[str | None, ...]


@dataclass
class PatchSample:
    """Loaded Sentinel-2 patch with aligned bands, valid mask, and metadata."""

    patch_id: str
    roi_id: str
    image: np.ndarray  # (6, H, W) float32
    valid_mask: np.ndarray  # (H, W) bool
    label: np.ndarray | None  # (H, W) uint8/int64 with IGNORE=255
    crs: CRS | None
    transform: Affine
    sun_azimuth: float | None
    sun_zenith: float | None
    sun_angle_valid: bool


def read_geotiff(path: str | Path) -> tuple[np.ndarray, RasterMetadata]:
    """Read a GeoTIFF file and return (array, RasterMetadata)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoTIFF not found: {p}")
    with rasterio.open(p) as src:
        data = src.read()
        meta = RasterMetadata(
            crs=src.crs,
            transform=src.transform,
            shape=data.shape,
            nodata=src.nodata,
            dtype=str(data.dtype),
            descriptions=tuple(src.descriptions),
        )
    return data, meta


def write_geotiff(
    path: str | Path,
    array: np.ndarray,
    crs: CRS | str | None,
    transform: Affine,
    nodata: float | int | None = None,
    descriptions: Sequence[str] | None = None,
    compress: str | None = None,
) -> Path:
    """Write a 2D (H, W) or 3D (C, H, W) array to a GeoTIFF preserving CRS and transform."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    count, height, width = arr.shape
    crs_obj = CRS.from_user_input(crs) if crs is not None else None

    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": arr.dtype,
        "crs": crs_obj,
        "transform": transform,
        "nodata": nodata,
    }
    if compress:
        profile["compress"] = compress

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr)
        if descriptions is not None:
            for idx, desc in enumerate(descriptions, start=1):
                if idx <= count and desc is not None:
                    dst.set_band_description(idx, str(desc))
    return out_path


def reproject_to_grid(
    src_array: np.ndarray,
    src_crs: CRS | None,
    src_transform: Affine,
    dst_crs: CRS | None,
    dst_transform: Affine,
    dst_shape: tuple[int, int],
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float | int | None = None,
    dst_nodata: float | int | None = None,
) -> np.ndarray:
    """Reproject/resample a (C, H, W) or (H, W) raster onto a target grid."""
    was_2d = src_array.ndim == 2
    src = src_array[np.newaxis, :, :] if was_2d else src_array
    bands = src.shape[0]
    dst = np.empty((bands, dst_shape[0], dst_shape[1]), dtype=src.dtype)

    effective_src_crs = src_crs if src_crs is not None else dst_crs
    effective_dst_crs = dst_crs if dst_crs is not None else src_crs
    if effective_src_crs is None or effective_dst_crs is None:
        raise ValueError("Cannot reproject without a valid CRS on source or target grid.")

    for b in range(bands):
        reproject(
            source=src[b],
            destination=dst[b],
            src_transform=src_transform,
            src_crs=effective_src_crs,
            dst_transform=dst_transform,
            dst_crs=effective_dst_crs,
            resampling=resampling,
            src_nodata=src_nodata,
            dst_nodata=dst_nodata,
        )
    return dst[0] if was_2d else dst


def validate_labels(
    mask: np.ndarray,
    label_map: Mapping[int, int] | None = None,
    allow_unknown: bool = False,
) -> np.ndarray:
    """Validate and optionally remap semantic segmentation labels.

    Args:
        mask: Raw integer label array.
        label_map: Optional mapping from dataset release codes to internal codes
            (clear=0, thick_cloud=1, thin_cloud=2, shadow=3, ignore=255).
        allow_unknown: If False (default), any code not in VALID_LABEL_CODES raises
            ValueError. If True, unknown codes are explicitly mapped to IGNORE=255.
    """
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D label mask, got shape {arr.shape}")

    if not np.issubdtype(arr.dtype, np.integer):
        if np.any(~np.isfinite(arr)):
            raise ValueError("Label mask contains non-finite float values.")
        arr_int = arr.astype(np.int64)
        if not np.array_equal(arr, arr_int):
            raise ValueError("Label mask contains non-integer values.")
        arr = arr_int
    else:
        arr = arr.astype(np.int64, copy=False)

    unique_vals = set(int(v) for v in np.unique(arr))

    if label_map is not None:
        out = np.full(arr.shape, IGNORE, dtype=np.uint8)
        unmapped = unique_vals - set(label_map.keys())
        if unmapped and not allow_unknown:
            raise ValueError(f"Unmapped label codes encountered: {sorted(unmapped)}")
        if unmapped and allow_unknown:
            warnings.warn(
                f"Mapping unknown label codes {sorted(unmapped)} explicitly to IGNORE={IGNORE}.",
                UserWarning,
                stacklevel=2,
            )
        for src_code, dst_code in label_map.items():
            if dst_code not in VALID_LABEL_CODES:
                raise ValueError(f"Target label code {dst_code} is not in {sorted(VALID_LABEL_CODES)}")
            out[arr == src_code] = dst_code
        return out

    unknown = unique_vals - VALID_LABEL_CODES
    if unknown:
        if not allow_unknown:
            raise ValueError(
                f"Unknown label values {sorted(unknown)}; expected subset of {sorted(VALID_LABEL_CODES)}"
            )
        warnings.warn(
            f"Mapping unknown label codes {sorted(unknown)} explicitly to IGNORE={IGNORE}.",
            UserWarning,
            stacklevel=2,
        )
        out = arr.copy()
        for code in unknown:
            out[arr == code] = IGNORE
        return out.astype(np.uint8)

    return arr.astype(np.uint8)


def _select_and_order_bands(
    data: np.ndarray,
    descriptions: tuple[str | None, ...],
    band_order: Sequence[str] | None,
) -> np.ndarray:
    """Reorder bands to match EXPECTED_BANDS when descriptions or band_order are provided."""
    if data.shape[0] < len(EXPECTED_BANDS):
        raise ValueError(
            f"Expected at least {len(EXPECTED_BANDS)} spectral bands {EXPECTED_BANDS}, got {data.shape[0]}"
        )

    source_names: list[str] | None = None
    if band_order is not None:
        source_names = [BAND_ALIASES.get(b.upper(), b.upper()) for b in band_order]
    elif all(d is not None and d.strip() != "" for d in descriptions):
        source_names = [BAND_ALIASES.get(str(d).strip().upper(), str(d).strip().upper()) for d in descriptions]

    if source_names is None:
        if data.shape[0] != len(EXPECTED_BANDS):
            raise ValueError(
                f"Raster has {data.shape[0]} bands without band names; cannot safely infer {EXPECTED_BANDS}."
            )
        return data

    indices: list[int] = []
    for target in EXPECTED_BANDS:
        if target not in source_names:
            raise ValueError(f"Required band {target} missing from raster bands {source_names}")
        indices.append(source_names.index(target))
    return data[indices]


def load_patch(
    image_uri: str | Path,
    label_uri: str | Path | None = None,
    patch_id: str = "unknown",
    roi_id: str = "unknown",
    sun_azimuth: float | None = None,
    sun_zenith: float | None = None,
    sun_angle_valid: bool | None = None,
    band_order: Sequence[str] | None = None,
    label_map: Mapping[int, int] | None = None,
    allow_unknown_labels: bool = False,
) -> PatchSample:
    """Load an aligned 6-band Sentinel-2 patch and optional label mask."""
    raw_img, img_meta = read_geotiff(image_uri)
    ordered = _select_and_order_bands(raw_img, img_meta.descriptions, band_order)
    img = ordered.astype(np.float32)

    valid_mask = np.all(np.isfinite(img), axis=0)
    if img_meta.nodata is not None and np.isfinite(img_meta.nodata):
        valid_mask &= np.all(img != float(img_meta.nodata), axis=0)

    label_arr: np.ndarray | None = None
    if label_uri is not None and str(label_uri).strip() != "":
        raw_lbl, lbl_meta = read_geotiff(label_uri)
        if raw_lbl.shape[-2:] != img.shape[-2:] or lbl_meta.transform != img_meta.transform:
            if lbl_meta.crs is not None or img_meta.crs is not None:
                raw_lbl = reproject_to_grid(
                    raw_lbl,
                    lbl_meta.crs,
                    lbl_meta.transform,
                    img_meta.crs,
                    img_meta.transform,
                    (img.shape[1], img.shape[2]),
                    resampling=Resampling.nearest,
                    src_nodata=lbl_meta.nodata,
                    dst_nodata=IGNORE,
                )
            else:
                raise ValueError("Label shape/transform mismatch without CRS for reprojection.")

        label_arr = validate_labels(
            raw_lbl,
            label_map=label_map,
            allow_unknown=allow_unknown_labels,
        )
        # Ensure nodata/padding pixels are strictly excluded via IGNORE=255
        label_arr = label_arr.copy()
        label_arr[~valid_mask] = IGNORE

    # Clean non-finite pixels in image tensor after recording valid_mask
    img = np.where(valid_mask[np.newaxis, :, :], img, 0.0)

    az_ok = sun_azimuth is not None and np.isfinite(sun_azimuth)
    zen_ok = sun_zenith is not None and np.isfinite(sun_zenith) and (0.0 <= float(sun_zenith) < 80.0)
    angles_valid = bool(az_ok and zen_ok and (True if sun_angle_valid is None else sun_angle_valid))

    return PatchSample(
        patch_id=patch_id,
        roi_id=roi_id,
        image=img,
        valid_mask=valid_mask,
        label=label_arr,
        crs=img_meta.crs,
        transform=img_meta.transform,
        sun_azimuth=float(sun_azimuth) if az_ok else None,
        sun_zenith=float(sun_zenith) if zen_ok else None,
        sun_angle_valid=angles_valid,
    )


def compute_channel_stats(
    samples: Sequence[PatchSample] | Sequence[str | Path],
    radiometric_scale: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-band mean and std over valid pixels ONLY on the training set.

    Never pass validation or test samples to this function.
    """
    sum_c = np.zeros(len(EXPECTED_BANDS), dtype=np.float64)
    sum_sq_c = np.zeros(len(EXPECTED_BANDS), dtype=np.float64)
    count = 0

    for item in samples:
        if isinstance(item, PatchSample):
            sample = item
        else:
            sample = load_patch(item)

        mask = sample.valid_mask
        if not np.any(mask):
            continue
        scaled = sample.image[:, mask].astype(np.float64) / radiometric_scale
        sum_c += scaled.sum(axis=1)
        sum_sq_c += np.square(scaled).sum(axis=1)
        count += int(mask.sum())

    if count == 0:
        raise ValueError("Cannot compute channel stats: zero valid pixels in training samples.")

    mean = sum_c / count
    var = np.maximum(sum_sq_c / count - np.square(mean), 1e-12)
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_bands(
    image: np.ndarray,
    mean: np.ndarray | Sequence[float] | None = None,
    std: np.ndarray | Sequence[float] | None = None,
    radiometric_scale: float = 10000.0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply consistent radiometric scaling and z-score normalization."""
    scaled = image.astype(np.float32) / float(radiometric_scale)
    if mean is not None and std is not None:
        m = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
        s = np.maximum(np.asarray(std, dtype=np.float32).reshape(-1, 1, 1), 1e-6)
        scaled = (scaled - m) / s
    if valid_mask is not None:
        scaled = np.where(valid_mask[np.newaxis, :, :], scaled, 0.0)
    return scaled
