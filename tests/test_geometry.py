"""Unit tests for physics-guided shadow projection invariants (§2.4, §7.1, §9)."""

from __future__ import annotations

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import Affine

from shadowsense.geometry.projection import (
    compute_displacement_pixels,
    prior,
    prior_batch,
    prior_from_transform,
    shift,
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
