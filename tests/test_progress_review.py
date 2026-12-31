"""Unit tests for Progress Review diagnostics, UNet parameter counts, and SCL mapping."""

from __future__ import annotations

import numpy as np

from scripts.eval_external_baselines import map_sen2cor_scl_to_shadowsense
from scripts.run_progress_review_checks import _apply_hard_penalty, unet_layer_summary
from shadowsense.data.loader import CLEAR, IGNORE, SHADOW, THICK_CLOUD, THIN_CLOUD


def test_unet_exact_architecture_and_params() -> None:
    info = unet_layer_summary(base_channels=32)
    assert info["encoder_channels"] == [32, 64, 128]
    assert info["bottleneck_channels"] == 256
    assert info["total_params"] == 1927972


def test_sen2cor_scl_maps_nodata_and_defective_to_ignore() -> None:
    scl = np.array([[0, 1, 2, 3], [6, 8, 9, 10]], dtype=np.uint8)
    mapped = map_sen2cor_scl_to_shadowsense(scl)
    expected = np.array(
        [
            [IGNORE, IGNORE, CLEAR, SHADOW],
            [CLEAR, THICK_CLOUD, THICK_CLOUD, THIN_CLOUD],
        ],
        dtype=np.uint8,
    )
    assert np.array_equal(mapped, expected)


def test_hard_penalty_respects_support_and_cutoff() -> None:
    logits = np.zeros((4, 2, 2), dtype=np.float32)
    logits[SHADOW] = 2.0
    logits[CLEAR] = 1.0
    prior = np.array([[0.0, 0.5], [0.0, 0.5]], dtype=np.float32)
    support = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)

    pred, pen_count = _apply_hard_penalty(logits, prior, support, penalty=1e4, cutoff=0.1)
    assert pen_count == 1
    assert pred[0, 0] == CLEAR   # supported & prior <= 0.1 -> suppressed
    assert pred[0, 1] == SHADOW  # supported & prior > 0.1 -> kept
    assert pred[1, 0] == SHADOW  # zero support -> fallback kept
    assert pred[1, 1] == SHADOW  # zero support -> fallback kept
