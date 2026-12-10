"""Physics-guided solar shadow projection and candidate prior generation."""

from .projection import (
    DEFAULT_HEIGHTS_M,
    compute_displacement_pixels,
    prior,
    prior_batch,
    prior_from_transform,
    shift,
)

__all__ = [
    "DEFAULT_HEIGHTS_M",
    "compute_displacement_pixels",
    "prior",
    "prior_batch",
    "prior_from_transform",
    "shift",
]
