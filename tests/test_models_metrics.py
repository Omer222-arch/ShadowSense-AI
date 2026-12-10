"""Unit tests for ShadowFusion, missing angles, nodata loss/metrics, SSL gate, and ROI bootstrap (§7, §9)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from shadowsense.data.loader import CLEAR, EXPECTED_BANDS, IGNORE, SHADOW
from shadowsense.evaluation.bootstrap import paired_roi_bootstrap
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.models.fusion import ShadowFusion, ShadowSenseModel
from shadowsense.models.losses import MaskedSegmentationLoss
from shadowsense.models.ssl import verify_and_load_ssl_encoder
from shadowsense.models.unet import UNet


def test_shadow_fusion_zero_init_and_missing_angles_exact_baseline() -> None:
    torch.manual_seed(0)
    backbone = UNet(in_channels=6, num_classes=4, base_channels=8)
    model = ShadowSenseModel(backbone=backbone, variant="B4_soft_residual", heights_m=[500.0])
    model.eval()

    x = torch.randn(2, 6, 32, 32)
    # 1. At zero-init, output logits == baseline_logits even when angles are present
    out_init = model(x, sun_azimuth=[45.0, 90.0], sun_zenith=[35.0, 40.0])
    torch.testing.assert_close(out_init["logits"], out_init["baseline_logits"], atol=0.0, rtol=0.0)

    # 2. Perturb ShadowFusion weights so correction != 0 when available == 1
    assert model.fusion is not None
    for p in model.fusion.parameters():
        torch.nn.init.normal_(p, mean=0.5, std=0.1)

    # With missing/invalid angles, available == 0 -> exact baseline logits!
    out_missing = model(x, sun_azimuth=[None, 90.0], sun_zenith=[35.0, None])
    assert float(out_missing["available"].sum()) == 0.0
    torch.testing.assert_close(out_missing["logits"], out_missing["baseline_logits"], atol=0.0, rtol=0.0)


def test_nodata_excluded_from_loss_and_metrics() -> None:
    logits = torch.randn(1, 4, 8, 8, requires_grad=True)
    target1 = torch.full((1, 8, 8), CLEAR, dtype=torch.long)
    target1[:, :2, :] = IGNORE
    target1[:, 4:6, 4:6] = SHADOW

    criterion = MaskedSegmentationLoss(ignore_index=IGNORE, dice_weight=0.5)
    loss1 = criterion(logits, target1)

    # Changing logits on IGNORE pixels must not alter loss
    logits2 = logits.detach().clone()
    logits2[:, :, :2, :] += 100.0
    loss2 = criterion(logits2, target1)
    assert float(loss1.item()) == pytest.approx(float(loss2.item()), abs=1e-6)

    # Metrics must exclude IGNORE pixels
    acc = ConfusionAccumulator()
    pred = np.full((8, 8), CLEAR, dtype=np.uint8)
    pred[:2, :] = SHADOW  # Wrong on nodata, should be ignored!
    pred[4:6, 4:6] = SHADOW
    acc.update(pred, target1[0].numpy(), roi_id="roi_1")
    metrics = acc.compute()
    assert metrics["valid_pixels"] == 48  # 64 - 16 nodata pixels
    assert metrics["shadow_iou"] == pytest.approx(1.0)


def test_ssl_checkpoint_gate(tmp_path: Path) -> None:
    backbone = UNet(in_channels=6, num_classes=4, base_channels=8)

    # ImageNet claim must be rejected
    bad_ckpt = tmp_path / "imagenet.pt"
    torch.save(
        {
            "ssl_meta": {"method": "ImageNet", "bands": list(EXPECTED_BANDS), "radiometric_scale": 10000.0},
            "encoder_state_dict": backbone.state_dict(),
        },
        bad_ckpt,
    )
    with pytest.raises(ValueError, match="ImageNet"):
        verify_and_load_ssl_encoder(backbone, bad_ckpt)

    # Band mismatch must be rejected
    bad_bands = tmp_path / "wrong_bands.pt"
    torch.save(
        {
            "ssl_meta": {"method": "moco_v2", "bands": ["B04", "B03", "B02"], "radiometric_scale": 10000.0},
            "encoder_state_dict": backbone.state_dict(),
        },
        bad_bands,
    )
    with pytest.raises(ValueError, match="band order mismatch"):
        verify_and_load_ssl_encoder(backbone, bad_bands)

    # Valid SSL checkpoint succeeds
    good_ckpt = tmp_path / "moco_s2.pt"
    torch.save(
        {
            "ssl_meta": {
                "method": "moco_v2",
                "bands": list(EXPECTED_BANDS),
                "radiometric_scale": 10000.0,
                "backbone": "unet",
            },
            "encoder_state_dict": backbone.state_dict(),
        },
        good_ckpt,
    )
    meta = verify_and_load_ssl_encoder(backbone, good_ckpt)
    assert meta.method == "moco_v2"


def test_paired_roi_bootstrap() -> None:
    roi_a = {}
    roi_b = {}
    for i in range(6):
        cm_a = np.zeros((4, 4), dtype=np.int64)
        cm_a[0, 0] = 900
        cm_a[3, 3] = 50
        cm_a[3, 0] = 50  # 50% shadow recall/IoU
        cm_b = np.zeros((4, 4), dtype=np.int64)
        cm_b[0, 0] = 900
        cm_b[3, 3] = 80
        cm_b[3, 0] = 20  # 80% shadow IoU
        roi_a[f"roi_{i}"] = cm_a
        roi_b[f"roi_{i}"] = cm_b

    res = paired_roi_bootstrap(roi_a, roi_b, n_bootstrap=200, seed=42)
    assert res["diff_point"] == pytest.approx(0.3, abs=1e-6)
    assert res["ci_low"] > 0.0
