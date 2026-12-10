"""Neural segmentation models, residual geometry fusion, SSL hooks, and losses."""

from .fusion import MODEL_VARIANTS, ShadowFusion, ShadowSenseModel
from .losses import MaskedSegmentationLoss, compute_class_weights
from .ssl import SSLCheckpointMetadata, verify_and_load_ssl_encoder
from .unet import ResNet18UNet, UNet, build_backbone

__all__ = [
    "MODEL_VARIANTS",
    "MaskedSegmentationLoss",
    "ResNet18UNet",
    "SSLCheckpointMetadata",
    "ShadowFusion",
    "ShadowSenseModel",
    "UNet",
    "build_backbone",
    "compute_class_weights",
    "verify_and_load_ssl_encoder",
]
