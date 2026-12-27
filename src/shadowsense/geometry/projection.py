"""Pure no-wrap cloud-shadow projection, bounded-memory accumulators, and spatial support (§2.4, §7.1)."""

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


def _shift_accumulate_max_and_support(
    cloud: np.ndarray,
    valid_source: np.ndarray,
    dr: int,
    dc: int,
    prior_acc: np.ndarray,
    support_acc: np.ndarray,
) -> None:
    """Update running max prior and support sum in-place without allocating full shifted arrays."""
    H, W = cloud.shape
    dr_i = int(dr)
    dc_i = int(dc)
    r0, r1 = max(0, -dr_i), min(H, H - dr_i)
    c0, c1 = max(0, -dc_i), min(W, W - dc_i)
    if r1 > r0 and c1 > c0:
        dst_r0, dst_r1 = r0 + dr_i, r1 + dr_i
        dst_c0, dst_c1 = c0 + dc_i, c1 + dc_i
        np.maximum(
            prior_acc[dst_r0:dst_r1, dst_c0:dst_c1],
            cloud[r0:r1, c0:c1],
            out=prior_acc[dst_r0:dst_r1, dst_c0:dst_c1],
        )
        support_acc[dst_r0:dst_r1, dst_c0:dst_c1] += valid_source[r0:r1, c0:c1]


def _shift_accumulate_weighted_and_support(
    cloud: np.ndarray,
    valid_source: np.ndarray,
    dr: int,
    dc: int,
    weight: float,
    prior_acc: np.ndarray,
    support_acc: np.ndarray,
) -> None:
    """Update running weighted sum prior and support sum in-place."""
    H, W = cloud.shape
    dr_i = int(dr)
    dc_i = int(dc)
    r0, r1 = max(0, -dr_i), min(H, H - dr_i)
    c0, c1 = max(0, -dc_i), min(W, W - dc_i)
    if r1 > r0 and c1 > c0:
        dst_r0, dst_r1 = r0 + dr_i, r1 + dr_i
        dst_c0, dst_c1 = c0 + dc_i, c1 + dc_i
        prior_acc[dst_r0:dst_r1, dst_c0:dst_c1] += weight * cloud[r0:r1, c0:c1]
        support_acc[dst_r0:dst_r1, dst_c0:dst_c1] += valid_source[r0:r1, c0:c1]


def _parse_pixel_spacing(pixel_m: float | tuple[float, float]) -> tuple[float, float]:
    """Return (pixel_y_m, pixel_x_m) allowing non-square metric pixels."""
    if isinstance(pixel_m, (tuple, list)):
        if len(pixel_m) != 2:
            raise ValueError(f"Expected (pixel_y_m, pixel_x_m), got {pixel_m!r}")
        py, px = float(pixel_m[0]), float(pixel_m[1])
    else:
        py = px = float(pixel_m)
    if not (np.isfinite(py) and np.isfinite(px)) or py <= 0.0 or px <= 0.0:
        raise ValueError("invalid geometry: pixel spacing must be positive and finite")
    return py, px


def validate_geometry(
    az_deg: float | None,
    zen_deg: float | None,
    pixel_m: float | tuple[float, float],
) -> tuple[float, float]:
    """Validate solar azimuth [0, 360), zenith [0, 80), and pixel spacing; raise ValueError if invalid."""
    if az_deg is None or zen_deg is None:
        raise ValueError("invalid geometry: missing solar angles")
    az = float(az_deg)
    zen = float(zen_deg)
    _parse_pixel_spacing(pixel_m)
    if not (np.isfinite(az) and np.isfinite(zen)):
        raise ValueError("invalid geometry: non-finite values")
    if not (0.0 <= az < 360.0):
        raise ValueError(f"invalid geometry: solar azimuth {az} outside [0, 360)")
    if not (0.0 <= zen < 80.0):
        raise ValueError(f"invalid geometry: solar zenith {zen} outside [0, 80)")
    return az, zen


def validate_heights(heights_m: Sequence[float]) -> tuple[float, ...]:
    """Validate that candidate cloud heights are non-empty, finite, and strictly positive."""
    heights = tuple(float(h) for h in heights_m)
    if not heights:
        raise ValueError("invalid geometry: heights_m must not be empty")
    for h in heights:
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError(f"invalid cloud height: {h} (must be finite and > 0)")
    return heights


def compute_displacement_pixels(
    az_deg: float,
    zen_deg: float,
    height_m: float,
    pixel_m: float | tuple[float, float] = 10.0,
    transform: Affine | None = None,
) -> tuple[int, int]:
    """Compute integer (dr, dc) pixel shadow shift for a single cloud height.

    East displacement = -d * sin(alpha), North displacement = -d * cos(alpha),
    where d = h * tan(theta). For a standard north-up metric grid,
    dr = round(d * cos(alpha) / pixel_y_m), dc = round(-d * sin(alpha) / pixel_x_m).
    When an Affine transform is supplied, the inverse linear matrix maps (east, north)
    directly into grid (dc, dr) to handle rotated and non-square grids accurately.
    """
    az, zen = validate_geometry(az_deg, zen_deg, pixel_m)
    py_m, px_m = _parse_pixel_spacing(pixel_m)
    if not np.isfinite(height_m) or height_m <= 0.0:
        raise ValueError(f"invalid cloud height: {height_m}")

    a_rad, z_rad = np.deg2rad([az, zen])
    d = float(height_m) * float(np.tan(z_rad))
    east_m = -d * float(np.sin(a_rad))
    north_m = -d * float(np.cos(a_rad))

    if transform is None:
        dr = int(round((d * float(np.cos(a_rad))) / py_m))
        dc = int(round((-d * float(np.sin(a_rad))) / px_m))
        return dr, dc

    # Use inverse linear part of affine transform: [dx, dy] = [[a, b], [d, e]] @ [dc, dr]
    det = transform.a * transform.e - transform.b * transform.d
    if abs(det) < 1e-12:
        raise ValueError("Singular affine transform; cannot compute displacement.")
    dc_f = (transform.e * east_m - transform.b * north_m) / det
    dr_f = (-transform.d * east_m + transform.a * north_m) / det
    return int(round(dr_f)), int(round(dc_f))


def prior_with_support(
    cloud: np.ndarray,
    az_deg: float | None,
    zen_deg: float | None,
    pixel_m: float | tuple[float, float] = 10.0,
    heights_m: Sequence[float] = DEFAULT_HEIGHTS_M,
    combine: str = "max",
    transform: Affine | None = None,
    valid_mask: np.ndarray | None = None,
    height_weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bounded-memory candidate shadow prior and per-pixel spatial support in [0, 1].

    Returns:
        (prior_map, support_map): both float32 (H, W) arrays.
            - `prior_map` aggregates projected cloud probabilities across candidate heights
              using an in-place O(H*W) accumulator (no full 3D stack allocation).
            - `support_map` records the fraction of candidate heights whose source pixel
              falls inside `valid_mask` (or inside the patch boundary if `valid_mask` is None).
              Where `support_map == 0`, no source cloud context is observable inside the patch.
    """
    cloud_arr = np.asarray(cloud, dtype=np.float32)
    if cloud_arr.ndim != 2:
        raise ValueError(f"prior expects 2D cloud probability map, got shape {cloud_arr.shape}")
    if not np.all(np.isfinite(cloud_arr)):
        raise ValueError("cloud probability map contains NaN or Inf")
    cloud_arr = np.clip(cloud_arr, 0.0, 1.0)

    az, zen = validate_geometry(az_deg, zen_deg, pixel_m)
    heights = validate_heights(heights_m)

    if valid_mask is None:
        valid_src = np.ones(cloud_arr.shape, dtype=np.float32)
    else:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != cloud_arr.shape:
            raise ValueError(f"valid_mask shape {vm.shape} != cloud shape {cloud_arr.shape}")
        valid_src = vm.astype(np.float32)
        cloud_arr = np.where(vm, cloud_arr, 0.0).astype(np.float32)

    mode = combine.strip().lower()
    if mode not in {"max", "mean", "weighted"}:
        raise ValueError(f"Unsupported combine mode {combine!r}; expected 'max', 'mean', or 'weighted'.")

    if mode == "weighted":
        if height_weights is None:
            # Mild unimodal prior peaking in mid-troposphere (2-4 km) when weights not supplied
            raw_w = np.array([np.exp(-0.5 * ((h - 3000.0) / 2500.0) ** 2) for h in heights], dtype=np.float64)
        else:
            raw_w = np.asarray(height_weights, dtype=np.float64)
            if raw_w.shape != (len(heights),) or np.any(raw_w < 0) or raw_w.sum() <= 0:
                raise ValueError("height_weights must be non-negative with positive sum matching heights_m.")
        weights = (raw_w / raw_w.sum()).tolist()
    elif mode == "mean":
        weights = [1.0 / len(heights)] * len(heights)
    else:
        weights = [1.0] * len(heights)

    prior_acc = np.zeros(cloud_arr.shape, dtype=np.float32)
    support_acc = np.zeros(cloud_arr.shape, dtype=np.float32)

    for h, w in zip(heights, weights):
        dr, dc = compute_displacement_pixels(
            az_deg=az,
            zen_deg=zen,
            height_m=h,
            pixel_m=pixel_m,
            transform=transform,
        )
        if mode == "max":
            _shift_accumulate_max_and_support(cloud_arr, valid_src, dr, dc, prior_acc, support_acc)
        else:
            _shift_accumulate_weighted_and_support(
                cloud_arr, valid_src, dr, dc, float(w), prior_acc, support_acc
            )

    support_map = (support_acc / float(len(heights))).astype(np.float32)
    return prior_acc, support_map


def prior(
    cloud: np.ndarray,
    az_deg: float | None,
    zen_deg: float | None,
    pixel_m: float | tuple[float, float] = 10.0,
    heights_m: Sequence[float] = DEFAULT_HEIGHTS_M,
    combine: str = "max",
    transform: Affine | None = None,
    valid_mask: np.ndarray | None = None,
    height_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Project predicted cloud probabilities over plausible heights (§7.1)."""
    p_map, _ = prior_with_support(
        cloud=cloud,
        az_deg=az_deg,
        zen_deg=zen_deg,
        pixel_m=pixel_m,
        heights_m=heights_m,
        combine=combine,
        transform=transform,
        valid_mask=valid_mask,
        height_weights=height_weights,
    )
    return p_map


def prior_from_transform(
    cloud: np.ndarray,
    az_deg: float | None,
    zen_deg: float | None,
    transform: Affine,
    crs: CRS | str | None = None,
    heights_m: Sequence[float] = DEFAULT_HEIGHTS_M,
    combine: str = "max",
    valid_mask: np.ndarray | None = None,
    return_support: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute shadow candidate prior (and optional support) using raster Affine transform."""
    if crs is not None:
        crs_obj = CRS.from_user_input(crs)
        if crs_obj.is_geographic:
            raise ValueError(
                "Geographic (degree) CRS passed to prior_from_transform; project to a metric CRS first."
            )
    px_x = float(np.hypot(transform.a, transform.d))
    px_y = float(np.hypot(transform.b, transform.e))
    p_map, s_map = prior_with_support(
        cloud=cloud,
        az_deg=az_deg,
        zen_deg=zen_deg,
        pixel_m=(px_y, px_x),
        heights_m=heights_m,
        combine=combine,
        transform=transform,
        valid_mask=valid_mask,
    )
    return (p_map, s_map) if return_support else p_map


def prior_batch(
    clouds: np.ndarray,
    az_degs: Sequence[float | None],
    zen_degs: Sequence[float | None],
    pixel_m: float | tuple[float, float] = 10.0,
    heights_m: Sequence[float] = DEFAULT_HEIGHTS_M,
    combine: str = "max",
    valid_masks: np.ndarray | None = None,
    return_support: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute candidate priors, availability flags, and optional spatial support for a batch.

    When solar angles are missing or invalid for a sample, returns zero prior, zero support,
    and available=0.0 so ShadowFusion falls back deterministically to exact baseline logits.
    """
    B, H, W = clouds.shape
    priors = np.zeros((B, 1, H, W), dtype=np.float32)
    supports = np.zeros((B, 1, H, W), dtype=np.float32)
    available = np.zeros((B, 1, H, W), dtype=np.float32)

    for i in range(B):
        az = az_degs[i]
        zen = zen_degs[i]
        vm = valid_masks[i] if valid_masks is not None else None
        try:
            p, sup = prior_with_support(
                clouds[i],
                az_deg=az,
                zen_deg=zen,
                pixel_m=pixel_m,
                heights_m=heights_m,
                combine=combine,
                valid_mask=vm,
            )
            priors[i, 0] = p
            supports[i, 0] = sup
            available[i, 0] = 1.0
        except ValueError:
            priors[i, 0] = 0.0
            supports[i, 0] = 0.0
            available[i, 0] = 0.0

    if return_support:
        return priors, supports, available
    return priors, available


def shuffle_cloud_map(cloud: np.ndarray, seed: int = 42) -> np.ndarray:
    """Spatially permute pixels of a cloud map to break directional structure (control)."""
    arr = np.asarray(cloud, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    flat = arr.ravel().copy()
    rng.shuffle(flat)
    return flat.reshape(arr.shape)


def block_shuffle_cloud_map(cloud: np.ndarray, block_size: int = 16, seed: int = 42) -> np.ndarray:
    """Permute non-overlapping spatial blocks to preserve local cloud texture while breaking global direction."""
    arr = np.asarray(cloud, dtype=np.float32)
    H, W = arr.shape
    bs = max(1, int(block_size))
    n_bh = H // bs
    n_bw = W // bs
    if n_bh < 2 or n_bw < 2:
        return shuffle_cloud_map(arr, seed=seed)
    out = arr.copy()
    bh_w, bw_w = n_bh * bs, n_bw * bs
    blocks = out[:bh_w, :bw_w].reshape(n_bh, bs, n_bw, bs).transpose(0, 2, 1, 3).reshape(n_bh * n_bw, bs, bs)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(blocks.shape[0])
    out[:bh_w, :bw_w] = blocks[perm].reshape(n_bh, n_bw, bs, bs).transpose(0, 2, 1, 3).reshape(bh_w, bw_w)
    return out


def detect_off_patch_context(
    shape: tuple[int, int],
    az_deg: float | None,
    zen_deg: float | None,
    pixel_m: float | tuple[float, float] = 10.0,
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
