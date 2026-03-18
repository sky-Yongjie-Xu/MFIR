"""MFSR Model package.

Multi-Frame Super-Resolution using feature-level alignment and fusion.
"""

from .feature_fusion_model_inference import (
    FeatureFusionModel,
    FeatureFusionConfig,
)


__all__ = [
    "FeatureFusionModel",
    "FeatureFusionConfig",
]
