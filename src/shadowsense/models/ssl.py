"""Self-supervised learning checkpoint verification and loading (§2.3, §7.3 Checkpoint Gate)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from shadowsense.data.loader import EXPECTED_BANDS


@dataclass(frozen=True)
class SSLCheckpointMetadata:
    """Provenance metadata required by the §7.3 Checkpoint Gate."""

    method: str  # e.g. "moco_v2" or "deepcluster"
    bands: tuple[str, ...]
    radiometric_scale: float
    backbone: str
    source_commit: str = "unspecified"


def verify_and_load_ssl_encoder(
    model: nn.Module,
    checkpoint_path: str | Path,
    expected_bands: Sequence[str] = EXPECTED_BANDS,
    expected_scale: float = 10000.0,
) -> SSLCheckpointMetadata:
    """Load SSL encoder weights ONLY if band order and preprocessing metadata match.

    Enforces §7.3 Checkpoint Gate: rejects ImageNet or mismatched-band checkpoints
    instead of silently initializing a non-compatible encoder.
    """
    p = Path(checkpoint_path)
    if not p.exists():
        raise FileNotFoundError(f"SSL checkpoint not found: {p}")

    payload = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "ssl_meta" not in payload or "encoder_state_dict" not in payload:
        raise ValueError(
            "SSL checkpoint missing required 'ssl_meta' or 'encoder_state_dict' keys; "
            "refusing unverified weights."
        )

    meta_raw = payload["ssl_meta"]
    bands = tuple(meta_raw.get("bands", ()))
    if tuple(bands) != tuple(expected_bands):
        raise ValueError(
            f"SSL band order mismatch: checkpoint has {bands}, expected {tuple(expected_bands)}"
        )

    scale = float(meta_raw.get("radiometric_scale", -1.0))
    if abs(scale - expected_scale) > 1e-3:
        raise ValueError(
            f"SSL radiometric_scale mismatch: checkpoint has {scale}, expected {expected_scale}"
        )

    method = str(meta_raw.get("method", ""))
    if method.lower() == "imagenet":
        raise ValueError("ImageNet initialization cannot be loaded as an SSL MoCo/DeepCluster checkpoint.")

    encoder_sd = payload["encoder_state_dict"]
    missing, unexpected = model.load_state_dict(encoder_sd, strict=False)
    if not encoder_sd or len(missing) == len(model.state_dict()):
        raise ValueError("SSL encoder weights did not match any parameters in target backbone.")

    return SSLCheckpointMetadata(
        method=method,
        bands=bands,
        radiometric_scale=scale,
        backbone=str(meta_raw.get("backbone", "unknown")),
        source_commit=str(meta_raw.get("source_commit", "unspecified")),
    )
