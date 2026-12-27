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


def test_support_zero_fallback_and_mixed_batch_nan_safety() -> None:
    torch.manual_seed(0)
    backbone = UNet(in_channels=6, num_classes=4, base_channels=8)
    model = ShadowSenseModel(backbone=backbone, variant="B4_soft_residual", heights_m=[200.0])
    model.eval()
    assert model.fusion is not None
    for p in model.fusion.parameters():
        torch.nn.init.normal_(p, mean=0.5, std=0.1)

    # Direct ShadowFusion NaN-in-inactive-branch check (Review p.6: multiplying NaN by 0 still gave NaN)
    logits = torch.randn(2, 4, 16, 16)
    prior_nan = torch.zeros(2, 1, 16, 16)
    prior_nan[1, :, :4, :4] = float("nan")
    nir_nan = torch.randn(2, 1, 16, 16)
    nir_nan[1, :, :4, :4] = float("nan")
    avail = torch.tensor([1.0, 0.0]).view(2, 1, 1, 1).expand(2, 1, 16, 16)
    support = torch.ones(2, 1, 16, 16)
    support[0, :, :4, :] = 0.0
    fused = model.fusion(logits, prior_nan, nir_nan, avail, support=support)
    assert torch.all(torch.isfinite(fused))
    torch.testing.assert_close(fused[1], logits[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(fused[0, 3, :4, :], logits[0, 3, :4, :], atol=0.0, rtol=0.0)

    # End-to-end mixed batch on ShadowSenseModel: sample 0 valid, sample 1 missing angles
    x = torch.randn(2, 6, 32, 32)
    out_mixed = model(x, sun_azimuth=[0.0, None], sun_zenith=[60.0, 30.0])
    assert torch.all(torch.isfinite(out_mixed["logits"]))
    # Sample 1 (available == 0) must match baseline logits identically
    torch.testing.assert_close(
        out_mixed["logits"][1], out_mixed["baseline_logits"][1], atol=0.0, rtol=0.0
    )

    # On sample 0 (az=0, zen=60, h=200m -> dr=35 > H=32 -> zero support everywhere on 32x32)
    sup0 = out_mixed["support"][0, 0]
    zero_sup_mask = sup0 <= 0.0
    assert torch.any(zero_sup_mask)
    torch.testing.assert_close(
        out_mixed["logits"][0, 3][zero_sup_mask],
        out_mixed["baseline_logits"][0, 3][zero_sup_mask],
        atol=0.0,
        rtol=0.0,
    )


def test_support_only_shuffled_cloud_and_clear_water_retention() -> None:
    backbone = UNet(in_channels=6, num_classes=4, base_channels=8)
    x = torch.randn(1, 6, 32, 32)

    m_sup = ShadowSenseModel(backbone=backbone, variant="B5_support_only", heights_m=[100.0])
    out_sup = m_sup(x, sun_azimuth=[45.0], sun_zenith=[45.0])
    assert float(out_sup["prior"].sum()) == 0.0
    assert float(out_sup["support"].sum()) > 0.0

    m_shuf = ShadowSenseModel(backbone=backbone, variant="B6_shuffled_cloud", heights_m=[100.0])
    out_shuf = m_shuf(x, sun_azimuth=[45.0], sun_zenith=[45.0])
    assert out_shuf["logits"].shape == (1, 4, 32, 32)

    acc = ConfusionAccumulator()
    target = np.zeros((4, 4), dtype=np.uint8)
    water = np.zeros((4, 4), dtype=bool)
    water[:2, :] = True  # 8 water pixels
    pred = np.zeros((4, 4), dtype=np.uint8)
    pred[0, :2] = SHADOW  # 2 false-positive water pixels -> 25% FP, 75% retention
    acc.update(pred, target, roi_id="r1", water_mask=water)
    m = acc.compute()
    assert m["water_fp_rate"] == pytest.approx(0.25)
    assert m["clear_water_retention"] == pytest.approx(0.75)


def test_water_metrics_audit_cases() -> None:
    """P0 Evaluation unit tests (Audit p.5 & shadowsense_water_audit.py)."""
    from shadowsense.data.loader import THICK_CLOUD, THIN_CLOUD

    # 1. All-cloud prediction over clear water -> 0.0 true retention, 1.0 lost to cloud
    acc_cloud = ConfusionAccumulator()
    t = np.zeros((1, 100), dtype=np.uint8)
    w = np.ones((1, 100), dtype=bool)
    p_all_cloud = np.full((1, 100), THICK_CLOUD, dtype=np.uint8)
    acc_cloud.update(p_all_cloud, t, roi_id="r1", water_mask=w)
    mc = acc_cloud.compute()
    assert mc["clear_water_retention"] == pytest.approx(0.0)
    assert mc["clear_water_lost_to_cloud"] == pytest.approx(1.0)
    assert mc["water_fp_rate"] == pytest.approx(0.0)

    # 2. Mixed 60 clear + 30 cloud + 10 shadow example from Audit p.3
    acc_ex = ConfusionAccumulator()
    p_ex = np.array([[CLEAR] * 60 + [THIN_CLOUD] * 30 + [SHADOW] * 10], dtype=np.uint8)
    acc_ex.update(p_ex, t, roi_id="r1", water_mask=w)
    me = acc_ex.compute()
    assert me["clear_water_retention"] == pytest.approx(0.6)
    assert me["clear_water_lost_to_shadow"] == pytest.approx(0.1)
    assert me["clear_water_lost_to_cloud"] == pytest.approx(0.3)

    # 3. No water pixels -> undefined (None) rates
    acc_nowat = ConfusionAccumulator()
    acc_nowat.update(p_ex, t, roi_id="r1", water_mask=np.zeros((1, 100), dtype=bool))
    mn = acc_nowat.compute()
    assert mn["clear_water_retention"] is None
    assert mn["water_fp_rate"] is None

    # 4. True shadow on water + IGNORE labels + invalid predictions counted cleanly
    acc_mix = ConfusionAccumulator()
    t_mix = np.array([[CLEAR, SHADOW, IGNORE, THIN_CLOUD]], dtype=np.uint8)
    p_mix = np.array([[SHADOW, SHADOW, IGNORE, CLEAR]], dtype=np.uint8)
    w_mix = np.array([[True, True, True, True]])
    acc_mix.update(p_mix, t_mix, roi_id="r1", water_mask=w_mix)
    mm = acc_mix.compute()
    assert mm["water_valid_pixels"] == 3
    assert mm["reference_clear_water"] == 1
    assert mm["reference_nonshadow_water"] == 2
    assert mm["shadow_false_positive_rate_on_water"] == pytest.approx(0.5)

    acc_inv = ConfusionAccumulator()
    t_inv = np.array([[CLEAR, CLEAR]], dtype=np.uint8)
    p_inv = np.array([[CLEAR, 255]], dtype=np.uint8)  # Invalid prediction 255 on valid target
    acc_inv.update(p_inv, t_inv, roi_id="r1", water_mask=np.array([[True, True]]))
    mi = acc_inv.compute()
    assert mi["invalid_predictions"] == 1
    assert mi["valid_pixels"] == 1

