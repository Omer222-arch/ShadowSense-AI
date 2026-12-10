"""Pure no-wrap cloud-shadow projection and height-sweep candidate prior (§2.4, §7.1)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine

# Initial height sweep from 0.5 km to 8.0 km (in 0.5 km steps) per §7.1; tune on val only.
DEFAULT_HEIGHTS_M: tuple[float, ...] = tuple(float(h) for h in range(500, 8500, 500))


def shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Translate a 2D array by (dr, dc) pixels with zero padding and NO wrap-around."""
    arr = np.asarray(a)
    if arr.ndim != 2:
        raise ValueError(f"shift expects a 2D array, got shape {arr.shape}")
    out = np.zeros_like(arr)
    H, W = arr.shape
    dr_i = int(dr)
    dc_i = int(dc)
    r0, r1 = max(0, -dr_i), min(H, H - dr_i)
    c0, c1 = max(0, -dc_i), min(W, W - dc_i)
    if r1 > r0 and c1 > c0:
        out[r0 + dr_i : r1 + dr_i, c0 + dc_i : c1 + dc_i] = arr[r0:r1, c0:c1]
    return out


def validate_geometry(az_deg: float | None, zen_deg: float | None, pixel_m: float) -> tuple[float, float]:
    """Validate solar azimuth, zenith, and pixel spacing; raise ValueError if invalid."""
    if az_deg is None or zen_deg is None:
        raise ValueError("invalid geometry: missing solar angles")
    az = float(az_deg)
    zen = float(zen_deg)
    px = float(pixel_m)
    if not (np.isfinite(az) and np.isfinite(zen) and np.isfinite(px)):
        raise ValueError("invalid geometry: non-finite values")
    if not (0.0 <= zen < 80.0 and px > 0.0):
        raise ValueError("invalid geometry")
    return az, zen


def compute_displacement_pixels(
    az_deg: float,
    zen_deg: float,
    height_m: float,
    pixel_m: float = 10.0,
    transform: Affine | None = None,
) -> tuple[int, int]:
    """Compute integer (dr, dc) pixel shadow shift for a single cloud height.

    East displacement = -d * sin(alpha), North displacement = -d * cos(alpha),
    where d = h * tan(theta). For a standard north-up metric grid,
    dr = round(d * cos(alpha) / pixel_m), dc = round(-d * sin(alpha) / pixel_m).
    When an Affine transform is supplied, the inverse linear matrix maps (east, north)
    directly into grid (dc, dr) to handle rotated grids accurately.
    """
    az, zen = validate_geometry(az_deg, zen_deg, pixel_m)
    if not np.isfinite(height_m) or height_m < 0.0:
        raise ValueError(f"invalid cloud height: {height_m}")

    a_rad, z_rad = np.deg2rad([az, zen])
    d = float(height_m) * float(np.tan(z_rad))
    east_m = -d * float(np.sin(a_rad))
    north_m = -d * float(np.cos(a_rad))

    if transform is None:
        dr = int(round((d * float(np.cos(a_rad))) / pixel_m))
        dc = int(round((-d * float(np.sin(a_rad))) / pixel_m))
        return dr, dc

    # Use inverse linear part of affine transform: [dx, dy] = [[a, b], [d, e]] @ [dc, dr]
    det = transform.a * transform.e - transform.b * transform.d
    if abs(det) < 1e-12:
        raise ValueError("Singular affine transform; cannot compute displacement.")
    dc_f = (transform.e * east_m - transform.b * north_m) / det
    dr_f = (-transform.d * east_m + transform.a * north_m) / det
    return int(round(dr_f)), int(round(dc_f))


def prior(
    cloud: np.ndarray,
    az_deg: float | None,
    zen_deg: float | None,
    pixel_m: float = 10.0,
    heights_m: Sequence[float] = DEFAULT_HEIGHTS_M,
    combine: str = "max",
    transform: Affine | None = None,
) -> np.ndarray:
    """Project predicted cloud probabilities over plausible heights (§7.1).

    Args:
        cloud: 2D array (H, W) of predicted cloud probabilities in [0, 1].
        az_deg: Grid-corrected solar azimuth in degrees clockwise from north.
        zen_deg: Solar zenith angle in degrees from vertical (0 <= zen_deg < 80).
        pixel_m: Pixel ground sampling distance in metres (> 0).
        heights_m: Cloud height hypotheses in metres.
        combine: Aggregation across heights ("max" or "mean").
        transform: Optional metric Affine transform for rotated grids.
    """
    cloud_arr = np.asarray(cloud, dtype=np.float32)
    if cloud_arr.ndim != 2:
        raise ValueError(f"prior expects 2D cloud probability map, got shape {cloud_arr.shape}")
    if not np.all(np.isfinite(cloud_arr)):
        raise ValueError("cloud probability map contains NaN or Inf")
    cloud_arr = np.clip(cloud_arr, 0.0, 1.0)

    az, zen = validate_geometry(az_deg, zen_deg, pixel_m)

    maps: list[np.ndarray] = []
    seen_shifts: set[tuple[int, int]] = set()
    for h in heights_m:
        dr, dc = compute_displacement_pixels(
            az_deg=az,
            zen_deg=zen,
            height_m=float(h),
            pixel_m=pixel_m,
            transform=transform,
        )
        if combine == "max" and (dr, dc) in seen_shifts:
            continue
        seen_shifts.add((dr, dc))
        maps.append(shift(cloud_arr, dr, dc))

    if not maps:
        return np.zeros_like(cloud_arr)
    if combine == "max":
        return np.maximum.reduce(maps).astype(np.float32)
    if combine == "mean":
        return np.mean(np.stack(maps, axis=0), axis=0).astype(np.float32)
    raise ValueError(f"Unsupported combine mode {combine!r}; expected 'max' or 'mean'.")


def prior_from_transform(
    cloud: np.ndarray,
    az_deg: float | None,
    zen_deg: float | None,
    transform: Affine,
    crs: CRS | str | None = None,
    heights_m: Sequence[float] = DEFAULT_HEIGHTS_M,
    combine: str = "max",
) -> np.ndarray:
    """Compute shadow candidate prior using raster Affine transform (and CRS check)."""
    if crs is not None:
        crs_obj = CRS.from_user_input(crs)
        if crs_obj.is_geographic:
            raise ValueError(
                "Geographic (degree) CRS passed to prior_from_transform; project to a metric CRS first."
            )
    pixel_m = float(np.hypot(transform.a, transform.d))
    return prior(
        cloud=cloud,
        az_deg=az_deg,
        zen_deg=zen_deg,
        pixel_m=pixel_m,
        heights_m=heights_m,
        combine=combine,
        transform=transform,
    )


def prior_batch(
    clouds: np.ndarray,
    az_degs: Sequence[float | None],
    zen_degs: Sequence[float | None],
    pixel_m: float = 10.0,
    heights_m: Sequence[float] = DEFAULT_HEIGHTS_M,
    combine: str = "max",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute candidate priors and availability flags for a batch of cloud probability maps.

    When solar angles are missing or invalid for a sample, returns a zero prior and
    available=0.0 so ShadowFusion falls back deterministically to exact baseline logits.
    """
    B, H, W = clouds.shape
    priors = np.zeros((B, 1, H, W), dtype=np.float32)
    available = np.zeros((B, 1, H, W), dtype=np.float32)

    for i in range(B):
        az = az_degs[i]
        zen = zen_degs[i]
        try:
            p = prior(
                clouds[i],
                az_deg=az,
                zen_deg=zen,
                pixel_m=pixel_m,
                heights_m=heights_m,
                combine=combine,
            )
            priors[i, 0] = p
            available[i, 0] = 1.0
        except ValueError:
            priors[i, 0] = 0.0
            available[i, 0] = 0.0

    return priors, available


def detect_off_patch_context(
    shape: tuple[int, int],
    az_deg: float | None,
    zen_deg: float | None,
    pixel_m: float = 10.0,
    max_height_m: float = 8000.0,
) -> bool:
    """Return True if projected shadows from clouds outside the patch could enter the patch."""
    try:
        dr, dc = compute_displacement_pixels(
            az_deg=float(az_deg),  # type: ignore[arg-type]
            zen_deg=float(zen_deg),  # type: ignore[arg-type]
            height_m=max_height_m,
            pixel_m=pixel_m,
        )
    except (TypeError, ValueError):
        return False
    H, W = shape
    return (abs(dr) > 0 or abs(dc) > 0) and (abs(dr) >= H * 0.1 or abs(dc) >= W * 0.1)
