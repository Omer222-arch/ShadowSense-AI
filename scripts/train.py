"""Reproducible training script for ShadowSense baselines and fusion variants (§7.2, §7.3)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from shadowsense.data.loader import (
    IGNORE,
    PatchSample,
    compute_channel_stats,
    load_patch,
    normalize_bands,
)
from shadowsense.data.registry import (
    ExperimentRegistry,
    collect_run_provenance,
    compute_dict_sha256,
    compute_file_sha256,
    compute_manifest_digest,
    load_manifest,
    nested_train_groups,
)
from shadowsense.evaluation.metrics import ConfusionAccumulator
from shadowsense.geometry.projection import DEFAULT_HEIGHTS_M, prior_batch
from shadowsense.models.fusion import ShadowSenseModel
from shadowsense.models.losses import MaskedSegmentationLoss, compute_class_weights
from shadowsense.models.ssl import verify_and_load_ssl_encoder
from shadowsense.models.unet import build_backbone


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class PatchDataset(Dataset):
    """In-memory or on-demand Sentinel-2 patch dataset with consistent geometry augmentations."""

    def __init__(
        self,
        df: pd.DataFrame,
        mean: np.ndarray,
        std: np.ndarray,
        radiometric_scale: float = 10000.0,
        crop_size: int | None = None,
        augment: bool = False,
        seed: int = 42,
        crops_per_patch: int = 1,
    ) -> None:
        self.samples: list[PatchSample] = []
        for row in df.itertuples(index=False):
            self.samples.append(
                load_patch(
                    image_uri=row.image_uri,
                    label_uri=row.label_uri,
                    patch_id=str(row.patch_id),
                    roi_id=str(row.roi_id),
                    sun_azimuth=None if pd.isna(row.sun_azimuth) else float(row.sun_azimuth),
                    sun_zenith=None if pd.isna(row.sun_zenith) else float(row.sun_zenith),
                    sun_angle_valid=bool(row.sun_angle_valid),
                )
            )
        self.mean = mean
        self.std = std
        self.radiometric_scale = float(radiometric_scale)
        self.crop_size = crop_size
        self.augment = augment
        self.crops_per_patch = max(1, int(crops_per_patch))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples) * self.crops_per_patch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx // self.crops_per_patch]
        img = normalize_bands(
            s.image,
            mean=self.mean,
            std=self.std,
            radiometric_scale=self.radiometric_scale,
            valid_mask=s.valid_mask,
        )
        lbl = s.label if s.label is not None else np.full(s.image.shape[1:], IGNORE, dtype=np.uint8)
        vm = s.valid_mask.copy()

        H, W = img.shape[1], img.shape[2]
        if self.crop_size is not None and (H > self.crop_size and W > self.crop_size):
            ch = self.crop_size
            if self.augment:
                r0 = int(self.rng.integers(0, H - ch + 1))
                c0 = int(self.rng.integers(0, W - ch + 1))
            else:
                r0 = (H - ch) // 2
                c0 = (W - ch) // 2
            img = img[:, r0 : r0 + ch, c0 : c0 + ch]
            lbl = lbl[r0 : r0 + ch, c0 : c0 + ch]
            vm = vm[r0 : r0 + ch, c0 : c0 + ch]

        # Note (§7.3): We intentionally avoid un-transformed flips/rotations on solar angles;
        # geometric projection runs in original raster orientation before any spatial transforms.
        return {
            "image": torch.from_numpy(img.copy()).float(),
            "label": torch.from_numpy(lbl.copy()).long(),
            "valid_mask": torch.from_numpy(vm.copy()).bool(),
            "patch_id": s.patch_id,
            "roi_id": s.roi_id,
            "sun_azimuth": float("nan") if not s.sun_angle_valid or s.sun_azimuth is None else float(s.sun_azimuth),
            "sun_zenith": float("nan") if not s.sun_angle_valid or s.sun_zenith is None else float(s.sun_zenith),
        }


def _cache_val_baseline_logits(
    model: ShadowSenseModel,
    loader: DataLoader,
    device: torch.device,
) -> list[torch.Tensor]:
    model.eval()
    cached: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            cached.append(model.backbone(batch["image"].to(device)).cpu())
    return cached


def _evaluate_loader(
    model: ShadowSenseModel,
    loader: DataLoader,
    device: torch.device,
    cached_baseline_logits: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    model.eval()
    acc = ConfusionAccumulator()
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            images = batch["image"].to(device)
            targets = batch["label"].numpy()
            vm = batch["valid_mask"].numpy()
            az = [None if np.isnan(x) else float(x) for x in batch["sun_azimuth"].numpy()]
            zen = [None if np.isnan(x) else float(x) for x in batch["sun_zenith"].numpy()]
            pre_base = cached_baseline_logits[b_idx] if cached_baseline_logits is not None else None
            out = model(
                images,
                sun_azimuth=az,
                sun_zenith=zen,
                valid_masks=vm,
                precomputed_baseline_logits=pre_base,
            )
            preds = torch.argmax(out["logits"], dim=1).cpu().numpy()
            for i in range(preds.shape[0]):
                acc.update(preds[i], targets[i], roi_id=str(batch["roi_id"][i]))
    return acc.compute()


def train_from_config(
    cfg: dict[str, Any],
    manifest_path: Path,
    seed: int,
    fraction: float,
    output_dir: Path,
    db_path: Path | None = None,
    device_str: str | None = None,
    sampling_seed: int | None = None,
) -> dict[str, Any]:
    """Train a ShadowSense model variant under strict split and leakage controls."""
    seed_everything(seed)
    sample_seed = seed if sampling_seed is None else int(sampling_seed)
    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    df = load_manifest(manifest_path, verify=True)
    train_ids = nested_train_groups(df, fraction=fraction, seed=sample_seed)
    train_df = df[df["patch_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if val_df.empty:
        raise ValueError("Manifest contains no validation samples.")

    scale = float(cfg.get("radiometric_scale", 10000.0))

    # If a baseline checkpoint is supplied (frozen baseline fusion per §7.2), reuse its exact norm stats
    baseline_ckpt_path = cfg.get("baseline_checkpoint")
    baseline_payload = None
    if baseline_ckpt_path:
        baseline_payload = torch.load(baseline_ckpt_path, map_location="cpu", weights_only=False)
        mean = np.asarray(baseline_payload["norm_stats"]["mean"], dtype=np.float32)
        std = np.asarray(baseline_payload["norm_stats"]["std"], dtype=np.float32)
    else:
        train_samples = [
            load_patch(
                row.image_uri,
                row.label_uri,
                patch_id=str(row.patch_id),
                roi_id=str(row.roi_id),
            )
            for row in train_df.itertuples(index=False)
        ]
        mean, std = compute_channel_stats(train_samples, radiometric_scale=scale)

    crop_size = cfg.get("crop_size", 256)
    crops_per_patch = int(cfg.get("crops_per_patch", 1))
    train_ds = PatchDataset(
        train_df,
        mean=mean,
        std=std,
        radiometric_scale=scale,
        crop_size=crop_size,
        augment=True,
        seed=seed,
        crops_per_patch=crops_per_patch,
    )
    val_ds = PatchDataset(
        val_df, mean=mean, std=std, radiometric_scale=scale, crop_size=None, augment=False, seed=seed
    )

    batch_size = int(cfg.get("batch_size", 4))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    variant = cfg.get("variant", "B1_unet")
    backbone = build_backbone(
        name=cfg.get("backbone", "unet"),
        in_channels=6,
        num_classes=4,
        base_channels=int(cfg.get("base_channels", 32)),
    )

    if variant == "B2_ssl_unet" and cfg.get("ssl_checkpoint"):
        verify_and_load_ssl_encoder(
            backbone,
            checkpoint_path=cfg["ssl_checkpoint"],
            expected_scale=scale,
        )

    freeze_backbone = bool(cfg.get("freeze_backbone", False) and baseline_payload is not None)
    model = ShadowSenseModel(
        backbone=backbone,
        variant=variant,
        pixel_m=float(cfg.get("pixel_m", 10.0)),
        heights_m=tuple(float(h) for h in cfg.get("heights_m", DEFAULT_HEIGHTS_M)),
        combine=str(cfg.get("combine", "max")),
        freeze_backbone=freeze_backbone,
    ).to(device)

    if baseline_payload is not None:
        # Load baseline U-Net weights into model.backbone (matching baseline_logits identically)
        sd = baseline_payload["model_state_dict"]
        backbone_sd = {
            k.removeprefix("backbone."): v for k, v in sd.items() if k.startswith("backbone.")
        }
        model.backbone.load_state_dict(backbone_sd, strict=True)

    class_weights = None
    if bool(cfg.get("use_class_weights", False)):
        train_targets = [s.label for s in train_ds.samples if s.label is not None]
        class_weights = compute_class_weights(train_targets)

    criterion = MaskedSegmentationLoss(
        ignore_index=IGNORE,
        class_weights=class_weights,
        dice_weight=float(cfg.get("dice_weight", 0.0)),
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    run_name = f"{cfg.get('experiment_name', variant)}_f{int(round(fraction * 100))}_s{seed}"
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"

    epochs = int(cfg.get("epochs", 20))
    patience = int(cfg.get("patience", 5))
    best_iou = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    cached_val_logits = _cache_val_baseline_logits(model, val_loader, device) if freeze_backbone else None

    if not trainable_params:
        # Deterministic zero-parameter evaluation variant (e.g., B3_hard_geometry on frozen B1)
        t0 = time.perf_counter()
        val_metrics = _evaluate_loader(model, val_loader, device, cached_baseline_logits=cached_val_logits)
        elapsed_s = time.perf_counter() - t0
        best_iou = float(val_metrics["shadow_iou"])
        best_epoch = 0
        best_val_metrics = val_metrics
        history.append({"epoch": 0, "train_loss": 0.0, "elapsed_s": elapsed_s, **val_metrics})
        print(
            f"[{run_name}] eval-only (no trainable params) "
            f"val_shadow_iou={best_iou:.4f} val_miou={float(val_metrics['miou']):.4f} "
            f"({elapsed_s:.1f}s)",
            flush=True,
        )
        _atomic_torch_save(
            {
                "model_state_dict": model.state_dict(),
                "config": {**cfg, "seed": seed, "sampling_seed": sample_seed, "label_fraction": fraction},
                "norm_stats": {
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "radiometric_scale": scale,
                },
                "train_patch_ids": train_ids,
                "best_epoch": best_epoch,
                "val_metrics": best_val_metrics,
            },
            ckpt_path,
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(cfg.get("lr", 5e-4)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
        )

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            if freeze_backbone:
                model.backbone.eval()

            total_loss = 0.0
            n_batches = 0
            for batch in train_loader:
                images = batch["image"].to(device)
                targets = batch["label"].to(device)
                vm = batch["valid_mask"].numpy()
                az = [None if np.isnan(x) else float(x) for x in batch["sun_azimuth"].numpy()]
                zen = [None if np.isnan(x) else float(x) for x in batch["sun_zenith"].numpy()]

                optimizer.zero_grad()
                out = model(images, sun_azimuth=az, sun_zenith=zen, valid_masks=vm)
                loss = criterion(out["logits"], targets)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item())
                n_batches += 1

            val_metrics = _evaluate_loader(
                model, val_loader, device, cached_baseline_logits=cached_val_logits
            )
            val_iou = float(val_metrics["shadow_iou"])
            train_loss = total_loss / max(1, n_batches)
            elapsed_s = time.perf_counter() - t0
            history.append({"epoch": epoch, "train_loss": train_loss, "elapsed_s": elapsed_s, **val_metrics})
            print(
                f"[{run_name}] epoch {epoch}/{epochs} loss={train_loss:.4f} "
                f"val_shadow_iou={val_iou:.4f} val_miou={float(val_metrics['miou']):.4f} "
                f"({elapsed_s:.1f}s)",
                flush=True,
            )

            if val_iou >= best_iou:
                best_iou = val_iou
                best_epoch = epoch
                best_val_metrics = val_metrics
                epochs_no_improve = 0
                _atomic_torch_save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": {**cfg, "seed": seed, "sampling_seed": sample_seed, "label_fraction": fraction},
                        "norm_stats": {
                            "mean": mean.tolist(),
                            "std": std.tolist(),
                            "radiometric_scale": scale,
                        },
                        "train_patch_ids": train_ids,
                        "best_epoch": best_epoch,
                        "val_metrics": best_val_metrics,
                    },
                    ckpt_path,
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

    manifest_digest = compute_manifest_digest(df)
    config_hash = compute_dict_sha256(cfg)
    ckpt_sha = compute_file_sha256(ckpt_path)
    baseline_ckpt_sha = compute_file_sha256(baseline_ckpt_path) if baseline_ckpt_path else ""
    summary_path = run_dir / "summary.json"
    summary = {
        "run_name": run_name,
        "variant": variant,
        "seed": seed,
        "sampling_seed": sample_seed,
        "label_fraction": fraction,
        "num_train_patches": len(train_ids),
        "manifest_digest": manifest_digest,
        "config_hash": config_hash,
        "checkpoint_sha256": ckpt_sha,
        "baseline_checkpoint_sha256": baseline_ckpt_sha,
        "provenance": collect_run_provenance(
            manifest_path,
            df,
            transforms={"norm_stats": {"mean": mean.tolist(), "std": std.tolist(), "radiometric_scale": scale}},
            seed=seed,
            sampling_seed=sample_seed,
            extra={"train_roi_ids": sorted(train_df["roi_id"].astype(str).unique().tolist())},
        ),
        "best_epoch": best_epoch,
        "best_val_shadow_iou": best_iou,
        "val_metrics": best_val_metrics,
        "checkpoint_path": str(ckpt_path),
    }
    _atomic_write_text(run_dir / "history.json", json.dumps(history, indent=2))
    _atomic_write_text(summary_path, json.dumps(summary, indent=2))

    if db_path is not None and db_path.exists():
        reg = ExperimentRegistry(db_path)
        reg.record_run(
            run_name,
            config_hash=config_hash,
            model_hash=ckpt_sha,
            status="complete",
            manifest_hash=manifest_digest,
            artifact_uri=str(summary_path),
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a ShadowSense segmentation model.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-seed", type=int, default=None, help="Optional ROI subsetting seed distinct from model init seed.")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--baseline-checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/registry.db"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.variant:
        cfg["variant"] = args.variant
    if args.baseline_checkpoint:
        cfg["baseline_checkpoint"] = str(args.baseline_checkpoint)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs

    summary = train_from_config(
        cfg=cfg,
        manifest_path=args.manifest,
        seed=args.seed,
        fraction=args.fraction,
        output_dir=args.output_dir,
        db_path=args.db,
        device_str=args.device,
        sampling_seed=args.sampling_seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
