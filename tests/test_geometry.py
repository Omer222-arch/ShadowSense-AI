"""Unit tests for physics-guided shadow projection invariants (§2.4, §7.1, §9)."""

from __future__ import annotations

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import Affine

from shadowsense.geometry.projection import (
    block_shuffle_cloud_map,
    compute_displacement_pixels,
    prior,
    prior_batch,
    prior_from_transform,
    prior_with_support,
    shift,
    shuffle_cloud_map,
)


def test_sun_north_and_east_displacement() -> None:
    # Sun north (0 deg) -> shadow cast south (positive row shift)
    dr_n, dc_n = compute_displacement_pixels(az_deg=0.0, zen_deg=45.0, height_m=1000.0, pixel_m=10.0)
    assert dr_n == 100
    assert dc_n == 0

    # Sun east (90 deg) -> shadow cast west (negative column shift)
    dr_e, dc_e = compute_displacement_pixels(az_deg=90.0, zen_deg=45.0, height_m=1000.0, pixel_m=10.0)
    assert dr_e == 0
    assert dc_e == -100


def test_zero_zenith_no_displacement() -> None:
    dr, dc = compute_displacement_pixels(az_deg=137.0, zen_deg=0.0, height_m=5000.0, pixel_m=10.0)
    assert (dr, dc) == (0, 0)

    cloud = np.zeros((16, 16), dtype=np.float32)
    cloud[5, 7] = 1.0
    out = prior(cloud, az_deg=137.0, zen_deg=0.0, pixel_m=10.0, heights_m=[1000.0, 5000.0])
    np.testing.assert_array_equal(out, cloud)


def test_shift_beyond_image_returns_all_zero() -> None:
    a = np.ones((16, 16), dtype=np.float32)
    np.testing.assert_array_equal(shift(a, 16, 0), np.zeros_like(a))
    np.testing.assert_array_equal(shift(a, -16, 0), np.zeros_like(a))
    np.testing.assert_array_equal(shift(a, 0, 20), np.zeros_like(a))
    np.testing.assert_array_equal(shift(a, 0, -20), np.zeros_like(a))


def test_no_wrap_around_opposite_edge() -> None:
    cloud = np.zeros((16, 16), dtype=np.float32)
    cloud[1, 1] = 1.0
    # Shift up-left by (-5, -5): pixel moves off top-left edge, must NOT wrap to bottom-right
    out = shift(cloud, -5, -5)
    assert float(out.sum()) == 0.0

    # Sun south (180 deg) casts shadow north (dr < 0); cloud at row 0 must vanish, not wrap to row 15
    c_top = np.zeros((16, 16), dtype=np.float32)
    c_top[0, 8] = 1.0
    p = prior(c_top, az_deg=180.0, zen_deg=45.0, pixel_m=10.0, heights_m=[50.0])
    assert float(p[-1, :].sum()) == 0.0
    assert float(p.sum()) == 0.0


def test_invalid_geometry_raises_and_batch_falls_back() -> None:
    cloud = np.ones((8, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        prior(cloud, az_deg=45.0, zen_deg=85.0, pixel_m=10.0)
    with pytest.raises(ValueError):
        prior(cloud, az_deg=45.0, zen_deg=-5.0, pixel_m=10.0)
    with pytest.raises(ValueError):
        prior(cloud, az_deg=None, zen_deg=30.0, pixel_m=10.0)

    p, avail = prior_batch(
        np.stack([cloud, cloud], axis=0),
        az_degs=[0.0, None],
        zen_degs=[45.0, 30.0],
        pixel_m=10.0,
        heights_m=[20.0],
    )
    assert float(avail[0, 0, 0, 0]) == 1.0
    assert float(avail[1, 0, 0, 0]) == 0.0
    assert float(p[1].sum()) == 0.0


def test_rotated_affine_transform_projection() -> None:
    # 90-degree rotated grid: +col points north (+y), +row points east (+x)
    # Affine(a=0, b=10, c=0, d=10, e=0, f=0) -> x = 10*row, y = 10*col
    tf = Affine(0.0, 10.0, 0.0, 10.0, 0.0, 0.0)
    # Sun north (az=0) -> shadow moves south (east_m=0, north_m=-1000) -> col_shift = -100, row_shift = 0
    dr, dc = compute_displacement_pixels(az_deg=0.0, zen_deg=45.0, height_m=1000.0, pixel_m=10.0, transform=tf)
    assert (dr, dc) == (0, -100)

    cloud = np.zeros((16, 16), dtype=np.float32)
    cloud[8, 8] = 1.0
    out = prior_from_transform(
        cloud, az_deg=0.0, zen_deg=45.0, transform=tf, crs=CRS.from_epsg(32632), heights_m=[20.0]
    )
    assert out[8, 6] == pytest.approx(1.0)


def test_357_shift_cases_against_reference() -> None:
    rng = np.random.default_rng(7)
    arr = rng.random((5, 7), dtype=np.float32)
    H, W = arr.shape
    for dr in range(-8, 9):
        for dc in range(-10, 11):
            expected = np.zeros_like(arr)
            for r in range(H):
                for c in range(W):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W:
                        expected[nr, nc] = arr[r, c]
            np.testing.assert_array_equal(shift(arr, dr, dc), expected)


def test_streaming_prior_equals_stacked_max_and_tracks_support() -> None:
    rng = np.random.default_rng(11)
    cloud = rng.random((64, 64), dtype=np.float32)
    heights = [500.0, 1000.0, 2000.0, 4000.0, 6000.0]
    az, zen, px = 35.0, 50.0, 10.0

    stacked = []
    for h in heights:
        dr, dc = compute_displacement_pixels(az, zen, h, pixel_m=px)
        stacked.append(shift(cloud, dr, dc))
    expected_max = np.maximum.reduce(stacked)

    p_stream, sup = prior_with_support(cloud, az_deg=az, zen_deg=zen, pixel_m=px, heights_m=heights, combine="max")
    np.testing.assert_allclose(p_stream, expected_max, atol=1e-6)
    assert sup.shape == (64, 64)
    assert float(sup.min()) >= 0.0 and float(sup.max()) <= 1.0
    # Pixels near the sunlit corner lose support as height increases
    assert float(sup[0, 63]) < 1.0


def test_invalid_azimuth_negative_empty_heights_nonsquare_and_combine_modes() -> None:
    cloud = np.ones((16, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="azimuth"):
        prior(cloud, az_deg=450.0, zen_deg=30.0, pixel_m=10.0)
    with pytest.raises(ValueError, match="heights_m"):
        prior(cloud, az_deg=45.0, zen_deg=30.0, pixel_m=10.0, heights_m=[])
    with pytest.raises(ValueError, match="cloud height"):
        prior(cloud, az_deg=45.0, zen_deg=30.0, pixel_m=10.0, heights_m=[-1000.0])

    # Non-square pixels: 20m row spacing, 10m col spacing
    dr_ns, dc_ns = compute_displacement_pixels(az_deg=45.0, zen_deg=45.0, height_m=1000.0, pixel_m=(20.0, 10.0))
    assert abs(dc_ns) > abs(dr_ns)

    # Sparse vs dense grids & weighted/mean combine modes
    p_mean = prior(cloud, az_deg=0.0, zen_deg=45.0, pixel_m=10.0, heights_m=[100.0, 200.0], combine="mean")
    p_weighted = prior(cloud, az_deg=0.0, zen_deg=45.0, pixel_m=10.0, heights_m=[100.0, 200.0], combine="weighted")
    assert p_mean.shape == p_weighted.shape == (16, 16)

    shuf = shuffle_cloud_map(np.arange(16, dtype=np.float32).reshape(4, 4), seed=42)
    assert float(shuf.sum()) == pytest.approx(float(np.arange(16).sum()))

    b_arr = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
    b_shuf = block_shuffle_cloud_map(b_arr, block_size=8, seed=42)
    assert b_shuf.shape == b_arr.shape
    assert float(b_shuf.sum()) == pytest.approx(float(b_arr.sum()))
