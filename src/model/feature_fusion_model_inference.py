"""Feature-Level Multi-Frame Fusion Model.

End-to-end trainable model that performs alignment and fusion in feature space.
This approach is more robust to heavy degradation compared to pixel-space alignment.

Architecture:
    Frames (B, N, 3, H, W)
           │
           ▼
    ┌─────────────────┐
    │  Shared Encoder │  Extract features from each frame
    └─────────────────┘
           │
           ▼
    (B, N, C, H/4, W/4)
           │
           ▼
    ┌─────────────────┐
    │  Deformable     │  Align features to reference frame
    │  Alignment      │  using learned offsets
    └─────────────────┘
           │
           ▼
    ┌─────────────────┐
    │  Temporal       │  Fuse aligned features with attention
    │  Fusion         │
    └─────────────────┘
           │
           ▼
    (B, C, H/4, W/4)
           │
           ▼
    ┌─────────────────┐
    │  Decoder        │  Reconstruct output image
    └─────────────────┘
           │
           ▼
    Output (B, 3, H, W)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d


@dataclass
class FeatureFusionConfig:
    """Configuration for Feature Fusion Model (Inference-only)."""

    # Input settings
    in_channels: int = 3
    max_frames: int = 16  # Maximum frames for temporal embedding (interpolated at runtime)

    # Encoder settings
    encoder_channels: list[int] = field(default_factory=lambda: [64, 128, 256])
    encoder_blocks_per_stage: int = 2

    # Alignment settings
    offset_channels: int = 64
    deform_groups: int = 8
    num_deform_layers: int = 3

    # Fusion settings
    fusion_type: Literal["attention", "adaptive"] = "attention"
    fusion_num_heads: int = 4

    # Decoder settings
    decoder_blocks_per_stage: int = 2

    # Output settings
    out_channels: int = 3

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            k: list(v) if isinstance(v, list) else v
            for k, v in self.__dict__.items()
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureFusionConfig":
        """Create from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class ResidualBlock(nn.Module):
    """Basic residual block with two convolutions and post-addition activation."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.lrelu(self.conv1(x))
        out = self.conv2(out)
        out = out + residual
        out = self.lrelu(out)  # Post-addition activation for better gradient flow
        return out


class Encoder(nn.Module):
    """Multi-scale feature encoder.

    Extracts hierarchical features with progressive downsampling.
    Output is at 1/4 resolution of input.

    Args:
        in_channels: Input image channels.
        channels: List of channel counts for each stage.
        blocks_per_stage: Number of residual blocks per stage.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: list[int] = [64, 128, 256],
        blocks_per_stage: int = 2,
    ):
        super().__init__()
        self.channels = channels

        # Initial convolution
        self.conv_first = nn.Conv2d(in_channels, channels[0], 3, 1, 1)

        # Encoder stages
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i, (in_ch, out_ch) in enumerate(zip(channels[:-1], channels[1:])):
            # Residual blocks
            blocks = nn.Sequential(
                *[ResidualBlock(in_ch) for _ in range(blocks_per_stage)]
            )
            self.stages.append(blocks)

            # Downsample
            self.downsamples.append(
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
            )

        # Final stage blocks
        self.final_blocks = nn.Sequential(
            *[ResidualBlock(channels[-1]) for _ in range(blocks_per_stage)]
        )

        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (B, C, H, W).

        Returns:
            Features (B, channels[-1], H/4, W/4).
        """
        feat = self.lrelu(self.conv_first(x))

        for stage, downsample in zip(self.stages, self.downsamples):
            feat = stage(feat)
            feat = self.lrelu(downsample(feat))

        feat = self.final_blocks(feat)
        return feat


class DeformableAlignmentModule(nn.Module):
    """Deformable convolution based alignment module.

    Aligns each frame's features to the reference frame using learned offsets.
    Uses pyramid deformable convolution for multi-scale alignment.

    Args:
        channels: Feature channels.
        offset_channels: Hidden channels for offset prediction.
        deform_groups: Number of deformable groups.
        num_layers: Number of cascaded deformable layers.
    """

    def __init__(
        self,
        channels: int = 256,
        offset_channels: int = 64,
        deform_groups: int = 8,
        num_layers: int = 3,
    ):
        super().__init__()
        self.channels = channels
        self.deform_groups = deform_groups
        self.num_layers = num_layers

        # Offset prediction networks (one per layer for cascade refinement)
        self.offset_convs = nn.ModuleList()
        self.deform_weights = nn.ParameterList()

        for i in range(num_layers):
            # Input: concatenated ref and source features (+ previous offset if not first)
            in_ch = channels * 2 if i == 0 else channels * 2 + 2 * deform_groups * 9

            offset_conv = nn.Sequential(
                nn.Conv2d(in_ch, offset_channels, 3, 1, 1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(offset_channels, offset_channels, 3, 1, 1),
                nn.LeakyReLU(0.1, inplace=True),
                # 2 * deform_groups * kernel_size^2 for offset
                nn.Conv2d(offset_channels, 2 * deform_groups * 9, 3, 1, 1),
            )
            # Initialize offset prediction to output near-zero offsets initially
            nn.init.zeros_(offset_conv[-1].weight)
            nn.init.zeros_(offset_conv[-1].bias)
            self.offset_convs.append(offset_conv)

            # Deformable conv weights - Kaiming initialization
            deform_weight = nn.Parameter(
                torch.empty(channels, channels // deform_groups, 3, 3)
            )
            nn.init.kaiming_normal_(deform_weight, a=0.1, mode='fan_out', nonlinearity='leaky_relu')
            self.deform_weights.append(deform_weight)

        # Final fusion conv
        self.fusion_conv = nn.Conv2d(channels, channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(
        self,
        ref_feat: torch.Tensor,
        src_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Align source features to reference.

        Args:
            ref_feat: Reference frame features (B, C, H, W).
            src_feat: Source frame features (B, C, H, W).

        Returns:
            Aligned source features (B, C, H, W).
        """
        aligned = src_feat
        prev_offset = None

        for i in range(self.num_layers):
            # Concatenate ref and current aligned features
            if prev_offset is None:
                offset_input = torch.cat([ref_feat, aligned], dim=1)
            else:
                offset_input = torch.cat([ref_feat, aligned, prev_offset], dim=1)

            # Predict offset with tanh to limit range [-max_offset, max_offset]
            max_offset = 5.0  # Maximum pixel displacement (conservative)
            offset = self.offset_convs[i](offset_input)
            offset = torch.tanh(offset / 5.0) * max_offset  # Softer scaling
            prev_offset = offset

            # Apply deformable convolution
            aligned = deform_conv2d(
                aligned,
                offset,
                self.deform_weights[i],
                padding=1,
            )
            aligned = self.lrelu(aligned)

        aligned = self.fusion_conv(aligned)
        return aligned


class TemporalAttentionFusion(nn.Module):
    """Temporal attention based fusion module.

    Fuses multiple aligned features using attention weights.
    Reference frame features are used as query, all frames as key/value.
    Supports dynamic number of frames via temporal embedding interpolation.

    Args:
        channels: Feature channels.
        num_heads: Number of attention heads.
        max_frames: Maximum number of frames (for temporal embedding size).
    """

    def __init__(
        self,
        channels: int = 256,
        num_heads: int = 4,
        max_frames: int = 16,
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.max_frames = max_frames

        # Projections
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)

        # Learnable temporal embeddings (max_frames, interpolated at runtime)
        self.temporal_embed = nn.Parameter(torch.randn(1, max_frames, channels, 1, 1) * 0.02)

        # Output refinement
        self.refine = nn.Sequential(
            ResidualBlock(channels),
            ResidualBlock(channels),
        )

    def _get_temporal_embed(self, num_frames: int) -> torch.Tensor:
        """Get temporal embeddings for given number of frames.

        Interpolates if num_frames differs from max_frames.

        Args:
            num_frames: Actual number of input frames.

        Returns:
            Temporal embeddings (1, num_frames, channels, 1, 1).
        """
        if num_frames == self.max_frames:
            return self.temporal_embed

        # Interpolate: (1, max_frames, C, 1, 1) -> (1, num_frames, C, 1, 1)
        embed = self.temporal_embed.squeeze(-1).squeeze(-1)  # (1, max_frames, C)
        embed = embed.permute(0, 2, 1)  # (1, C, max_frames)
        embed = F.interpolate(embed, size=num_frames, mode="linear", align_corners=False)
        embed = embed.permute(0, 2, 1)  # (1, num_frames, C)
        return embed.unsqueeze(-1).unsqueeze(-1)  # (1, num_frames, C, 1, 1)

    def forward(
        self,
        features: torch.Tensor,
        ref_idx: int | None = None,
    ) -> torch.Tensor:
        """Fuse aligned features.

        Args:
            features: Aligned features (B, N, C, H, W).
            ref_idx: Reference frame index. If None, uses frame 0.

        Returns:
            Fused features (B, C, H, W).
        """
        B, N, C, H, W = features.shape

        if ref_idx is None:
            ref_idx = 0  # Frame 0 is reference (aligned with target)

        # Add temporal embeddings (interpolated if needed)
        temporal_embed = self._get_temporal_embed(N)
        features = features + temporal_embed

        # Reference features as query
        ref_feat = features[:, ref_idx]  # (B, C, H, W)
        q = self.q_proj(ref_feat)  # (B, C, H, W)

        # All features as key/value
        features_flat = features.view(B * N, C, H, W)
        k = self.k_proj(features_flat).view(B, N, C, H, W)
        v = self.v_proj(features_flat).view(B, N, C, H, W)

        # Reshape for attention
        q = q.view(B, self.num_heads, self.head_dim, H * W)  # (B, heads, dim, HW)
        k = k.view(B, N, self.num_heads, self.head_dim, H * W)  # (B, N, heads, dim, HW)
        v = v.view(B, N, self.num_heads, self.head_dim, H * W)

        # Compute attention per spatial location
        # q: (B, heads, dim, HW) -> (B, heads, HW, dim)
        q = q.permute(0, 1, 3, 2)
        # k: (B, N, heads, dim, HW) -> (B, heads, HW, N, dim)
        k = k.permute(0, 2, 4, 1, 3)
        # v: (B, N, heads, dim, HW) -> (B, heads, HW, N, dim)
        v = v.permute(0, 2, 4, 1, 3)

        # Attention: (B, heads, HW, 1, dim) @ (B, heads, HW, dim, N) -> (B, heads, HW, 1, N)
        attn = torch.matmul(q.unsqueeze(-2), k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        # Apply attention: (B, heads, HW, 1, N) @ (B, heads, HW, N, dim) -> (B, heads, HW, 1, dim)
        out = torch.matmul(attn, v).squeeze(-2)  # (B, heads, HW, dim)

        # Reshape back
        out = out.permute(0, 1, 3, 2)  # (B, heads, dim, HW)
        out = out.reshape(B, C, H, W)

        out = self.out_proj(out)
        out = out + ref_feat  # Residual connection

        # Refine
        out = self.refine(out)
        return out


class AdaptiveFusion(nn.Module):
    """Adaptive weight based fusion.

    Learns per-pixel weights for each frame based on feature quality.
    Simpler alternative to attention fusion.
    Supports dynamic number of frames.

    Args:
        channels: Feature channels.
    """

    def __init__(self, channels: int = 256):
        super().__init__()
        self.channels = channels

        # Weight prediction network (frame-independent)
        # Process each frame separately then predict weights
        self.weight_conv1 = nn.Conv2d(channels, channels, 1)
        self.weight_conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.weight_conv3 = nn.Conv2d(channels, 1, 3, 1, 1)

        # Refinement after fusion
        self.refine = nn.Sequential(
            ResidualBlock(channels),
            ResidualBlock(channels),
        )

    def forward(
        self,
        features: torch.Tensor,
        ref_idx: int | None = None,
    ) -> torch.Tensor:
        """Fuse features with adaptive weights.

        Args:
            features: Aligned features (B, N, C, H, W).
            ref_idx: Not used, kept for API compatibility.

        Returns:
            Fused features (B, C, H, W).
        """
        B, N, C, H, W = features.shape

        # Compute weight for each frame independently
        weights_list = []
        for i in range(N):
            feat = features[:, i]  # (B, C, H, W)
            w = F.leaky_relu(self.weight_conv1(feat), 0.1)
            w = F.leaky_relu(self.weight_conv2(w), 0.1)
            w = self.weight_conv3(w)  # (B, 1, H, W)
            weights_list.append(w)

        weights = torch.cat(weights_list, dim=1)  # (B, N, H, W)
        weights = F.softmax(weights, dim=1)

        # Weighted sum
        weights = weights.unsqueeze(2)  # (B, N, 1, H, W)
        fused = (features * weights).sum(dim=1)  # (B, C, H, W)

        fused = self.refine(fused)
        return fused


class Decoder(nn.Module):
    """Feature decoder with progressive upsampling.

    Reconstructs the output image from fused features.

    Args:
        in_channels: Input feature channels.
        channels: List of channel counts for each stage (reverse of encoder).
        out_channels: Output image channels.
        blocks_per_stage: Number of residual blocks per stage.
    """

    def __init__(
        self,
        in_channels: int = 256,
        channels: list[int] = [128, 64],
        out_channels: int = 3,
        blocks_per_stage: int = 2,
    ):
        super().__init__()

        # Upsample stages
        self.upsamples = nn.ModuleList()
        self.stages = nn.ModuleList()

        all_channels = [in_channels] + channels
        for i, (in_ch, out_ch) in enumerate(zip(all_channels[:-1], all_channels[1:])):
            # Upsample
            self.upsamples.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch * 4, 3, 1, 1),
                    nn.PixelShuffle(2),
                    nn.LeakyReLU(0.1, inplace=True),
                )
            )

            # Residual blocks
            self.stages.append(
                nn.Sequential(
                    *[ResidualBlock(out_ch) for _ in range(blocks_per_stage)]
                )
            )

        # Final output conv
        self.conv_last = nn.Sequential(
            nn.Conv2d(channels[-1], channels[-1], 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels[-1], out_channels, 3, 1, 1),
        )

        # Initialize last conv to output values in reasonable range
        # Small weights + bias=0.5 so initial output is around 0.5 (mid-gray)
        nn.init.xavier_uniform_(self.conv_last[-1].weight, gain=0.1)
        nn.init.constant_(self.conv_last[-1].bias, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input features (B, C, H, W).

        Returns:
            Output image (B, out_channels, H*4, W*4).
        """
        for upsample, stage in zip(self.upsamples, self.stages):
            x = upsample(x)
            x = stage(x)

        x = self.conv_last(x)
        return x


class FeatureFusionModel(nn.Module):
    """Feature-level multi-frame fusion model (Inference-only).

    Inference-only model for multi-frame image restoration.
    Performs alignment and fusion in feature space for robustness
    to heavy degradation. Supports dynamic number of input frames.

    Args:
        config: Model configuration.
    """

    def __init__(self, config: FeatureFusionConfig):
        super().__init__()
        self.config = config

        # Shared encoder for all frames
        self.encoder = Encoder(
            in_channels=config.in_channels,
            channels=config.encoder_channels,
            blocks_per_stage=config.encoder_blocks_per_stage,
        )

        feat_channels = config.encoder_channels[-1]

        # Deformable alignment module
        self.alignment = DeformableAlignmentModule(
            channels=feat_channels,
            offset_channels=config.offset_channels,
            deform_groups=config.deform_groups,
            num_layers=config.num_deform_layers,
        )

        # Fusion module (dynamic frame support)
        if config.fusion_type == "attention":
            self.fusion = TemporalAttentionFusion(
                channels=feat_channels,
                num_heads=config.fusion_num_heads,
                max_frames=config.max_frames,
            )
        else:
            self.fusion = AdaptiveFusion(
                channels=feat_channels,
            )

        # Decoder
        decoder_channels = config.encoder_channels[-2::-1]  # Reverse, excluding last
        self.decoder = Decoder(
            in_channels=feat_channels,
            channels=decoder_channels,
            out_channels=config.out_channels,
            blocks_per_stage=config.decoder_blocks_per_stage,
        )


    def forward(
        self,
        frames: torch.Tensor,
        ref_idx: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            frames: Input frames (B, N, C, H, W) in [0, 1].
            ref_idx: Reference frame index. If None, uses middle frame.

        Returns:
            Dictionary containing:
                - output: Restored image (B, C, H, W)
                - features: Encoded features (B, N, feat_ch, H/4, W/4)
                - aligned_features: Aligned features (B, N, feat_ch, H/4, W/4)
                - fused_features: Fused features (B, feat_ch, H/4, W/4)
        """
        B, N, C, H, W = frames.shape

        if ref_idx is None:
            ref_idx = 0  # Frame 0 is reference (aligned with target)

        # Encode all frames with shared encoder
        frames_flat = frames.view(B * N, C, H, W)
        features_flat = self.encoder(frames_flat)
        _, feat_ch, feat_h, feat_w = features_flat.shape
        features = features_flat.view(B, N, feat_ch, feat_h, feat_w)

        # Reference features
        ref_feat = features[:, ref_idx]

        # Align all frames to reference
        aligned_features = []
        for i in range(N):
            if i == ref_idx:
                aligned_features.append(ref_feat)
            else:
                aligned = self.alignment(ref_feat, features[:, i])
                aligned_features.append(aligned)

        aligned_features = torch.stack(aligned_features, dim=1)  # (B, N, C, H, W)

        # Fuse aligned features
        fused_features = self.fusion(aligned_features, ref_idx)

        # Decode to output image
        decoded = self.decoder(fused_features)

        # Clamp to [0, 1] range
        output = torch.clamp(decoded, 0.0, 1.0)

        return {
            "output": output,
            "features": features,
            "aligned_features": aligned_features,
            "fused_features": fused_features,
        }

    def load_state_dict_with_compatibility(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = False,
    ) -> tuple[list[str], list[str]]:
        """Load state dict with checkpoint compatibility handling.

        Handles temporal_embed size mismatch by interpolating to max_frames.
        Also handles AdaptiveFusion weight_net -> weight_conv migration.

        Args:
            state_dict: State dict from checkpoint.
            strict: Whether to strictly enforce key matching.

        Returns:
            Tuple of (missing_keys, unexpected_keys).
        """
        # Handle temporal_embed size mismatch for attention fusion
        if "fusion.temporal_embed" in state_dict:
            old_embed = state_dict["fusion.temporal_embed"]
            old_num_frames = old_embed.shape[1]

            if hasattr(self.fusion, "max_frames") and old_num_frames != self.fusion.max_frames:
                # Interpolate: (1, old_frames, C, 1, 1) -> (1, max_frames, C, 1, 1)
                embed = old_embed.squeeze(-1).squeeze(-1)  # (1, old_frames, C)
                embed = embed.permute(0, 2, 1)  # (1, C, old_frames)
                embed = F.interpolate(
                    embed,
                    size=self.fusion.max_frames,
                    mode="linear",
                    align_corners=False,
                )
                embed = embed.permute(0, 2, 1)  # (1, max_frames, C)
                state_dict["fusion.temporal_embed"] = embed.unsqueeze(-1).unsqueeze(-1)

        # Handle AdaptiveFusion weight_net -> weight_conv migration
        # Old: weight_net.0, weight_net.2, weight_net.4
        # New: weight_conv1, weight_conv2, weight_conv3
        adaptive_mapping = {
            "fusion.weight_net.0.weight": "fusion.weight_conv1.weight",
            "fusion.weight_net.0.bias": "fusion.weight_conv1.bias",
            "fusion.weight_net.2.weight": "fusion.weight_conv2.weight",
            "fusion.weight_net.2.bias": "fusion.weight_conv2.bias",
            "fusion.weight_net.4.weight": "fusion.weight_conv3.weight",
            "fusion.weight_net.4.bias": "fusion.weight_conv3.bias",
        }

        for old_key, new_key in adaptive_mapping.items():
            if old_key in state_dict and new_key not in state_dict:
                state_dict[new_key] = state_dict.pop(old_key)

        return self.load_state_dict(state_dict, strict=strict)
