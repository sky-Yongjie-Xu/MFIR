"""Image quality metrics for MFSR model.

This module provides functions to compute PSNR and SSIM metrics
for evaluating super-resolution quality.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute Peak Signal-to-Noise Ratio.

    Args:
        pred: Predicted tensor in range [0, 1], shape (B, C, H, W) or (C, H, W).
        target: Target tensor in range [0, 1], same shape as pred.
        reduction: 'mean' for batch mean, 'none' for per-sample PSNR.

    Returns:
        PSNR value(s) in dB. Shape () if reduction='mean', (B,) if 'none'.
    """
    # Convert to float32 for numerical stability
    pred = pred.float()
    target = target.float()

    # Handle single image (no batch dimension)
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    # Compute MSE per sample
    mse = F.mse_loss(pred, target, reduction='none')
    mse = mse.view(mse.shape[0], -1).mean(dim=1)  # (B,)

    # Avoid log(0)
    mse = torch.clamp(mse, min=1e-10)

    psnr = 10 * torch.log10(1.0 / mse)

    if reduction == "mean":
        return psnr.mean()
    return psnr


class SSIMCalculator(nn.Module):
    """SSIM calculator with cached Gaussian window.

    Computes Structural Similarity Index efficiently by caching the
    Gaussian convolution window.

    Args:
        window_size: Size of the Gaussian window.
        sigma: Standard deviation of the Gaussian.
        channels: Number of image channels (default 3 for RGB).
    """

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        channels: int = 3,
    ):
        super().__init__()
        self.window_size = window_size
        self.channels = channels

        # Create and cache Gaussian window
        window = self._create_window(window_size, sigma, channels)
        self.register_buffer("window", window)

    def _create_window(
        self,
        window_size: int,
        sigma: float,
        channels: int,
    ) -> torch.Tensor:
        """Create 2D Gaussian window."""
        # 1D Gaussian
        coords = torch.arange(window_size, dtype=torch.float32)
        coords -= window_size // 2

        gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()

        # 2D Gaussian (outer product)
        window_2d = gauss.unsqueeze(1) @ gauss.unsqueeze(0)
        window_2d = window_2d.unsqueeze(0).unsqueeze(0)

        # Expand for all channels
        window = window_2d.expand(channels, 1, window_size, window_size).contiguous()

        return window

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute SSIM.

        Args:
            pred: Predicted tensor (B, C, H, W) in range [0, 1].
            target: Target tensor (B, C, H, W) in range [0, 1].
            reduction: 'mean' for batch mean, 'none' for per-sample SSIM.

        Returns:
            SSIM value(s). Shape () if reduction='mean', (B,) if 'none'.
        """
        # Convert to float32 for numerical stability
        pred = pred.float()
        target = target.float()

        # Handle single image
        if pred.dim() == 3:
            pred = pred.unsqueeze(0)
            target = target.unsqueeze(0)

        channels = pred.shape[1]
        padding = self.window_size // 2

        # Ensure window matches input channels
        if channels != self.channels:
            window = self._create_window(
                self.window_size, 1.5, channels
            ).to(pred.device)
        else:
            window = self.window

        # Compute means
        mu1 = F.conv2d(pred, window, padding=padding, groups=channels)
        mu2 = F.conv2d(target, window, padding=padding, groups=channels)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        # Compute variances and covariance
        sigma1_sq = F.conv2d(pred ** 2, window, padding=padding, groups=channels) - mu1_sq
        sigma2_sq = F.conv2d(target ** 2, window, padding=padding, groups=channels) - mu2_sq
        sigma12 = F.conv2d(pred * target, window, padding=padding, groups=channels) - mu1_mu2

        # SSIM constants
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        # SSIM map
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )

        # Per-sample mean
        ssim_per_sample = ssim_map.view(ssim_map.shape[0], -1).mean(dim=1)  # (B,)

        if reduction == "mean":
            return ssim_per_sample.mean()
        return ssim_per_sample


# Global cached SSIM calculator for convenience
_ssim_calculator: SSIMCalculator | None = None


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute Structural Similarity Index.

    Uses a cached Gaussian window for efficiency.

    Args:
        pred: Predicted tensor of shape (B, C, H, W) in range [0, 1].
        target: Target tensor of shape (B, C, H, W) in range [0, 1].
        window_size: Size of the Gaussian window.
        reduction: 'mean' for batch mean, 'none' for per-sample SSIM.

    Returns:
        SSIM value(s). Shape () if reduction='mean', (B,) if 'none'.
    """
    global _ssim_calculator

    # Create or reuse cached calculator
    if _ssim_calculator is None or _ssim_calculator.window_size != window_size:
        _ssim_calculator = SSIMCalculator(window_size=window_size)

    # Move to correct device
    if _ssim_calculator.window.device != pred.device:
        _ssim_calculator = _ssim_calculator.to(pred.device)

    return _ssim_calculator(pred, target, reduction=reduction)


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> dict[str, torch.Tensor]:
    """Compute all image quality metrics.

    Args:
        pred: Predicted tensor (B, C, H, W) in range [0, 1].
        target: Target tensor (B, C, H, W) in range [0, 1].
        reduction: 'mean' for batch mean, 'none' for per-sample metrics.

    Returns:
        Dictionary with 'psnr' and 'ssim' values.
    """
    return {
        "psnr": compute_psnr(pred, target, reduction=reduction),
        "ssim": compute_ssim(pred, target, reduction=reduction),
    }
