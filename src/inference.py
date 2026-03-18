#!/usr/bin/env python3
"""Inference script for Feature Fusion Model.

Model is automatically downloaded from HuggingFace Hub.

Usage:
    # Single sample inference
    python src/inference.py --input data/sample_000000

    # Batch inference on directory
    python src/inference.py --input data/val --output results/

    # With specific device
    python src/inference.py --input data/sample_000000 --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from model import FeatureFusionModel, FeatureFusionConfig
from model.metrics import compute_psnr, compute_ssim


# HuggingFace model configuration
HF_REPO_ID = "marduk-ra/MFIR"
HF_MODEL_FILENAME = "temporal_fusion_model.pth"


class MFSRInference:
    """Inference pipeline for Feature Fusion Model.

    Model is automatically downloaded from HuggingFace Hub.

    Args:
        device: Device to run inference on.
    """

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)

        # Download and load checkpoint from HuggingFace
        print(f"Downloading model from HuggingFace: {HF_REPO_ID}")
        checkpoint_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_MODEL_FILENAME,
        )

        print(f"Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        # Build model from config
        config_dict = ckpt["config"]
        if isinstance(config_dict, dict):
            config_dict = config_dict.copy()
        elif hasattr(config_dict, "to_dict"):
            config_dict = config_dict.to_dict()
        else:
            config_dict = vars(config_dict)

        # Remove training-only fields
        config_dict.pop("input_frames", None)
        if "max_frames" not in config_dict:
            config_dict["max_frames"] = 16

        config = FeatureFusionConfig.from_dict(config_dict)
        self.model = FeatureFusionModel(config)
        self.model.load_state_dict_with_compatibility(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.max_frames = config.max_frames
        print(f"Model loaded: supports up to {config.max_frames} frames, encoder {config.encoder_channels}")

        # Transform
        self.to_tensor = transforms.ToTensor()

    def load_sample(self, sample_dir: Path) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Load frames and target from sample directory.

        Args:
            sample_dir: Path to sample directory with frames/ and target.png.

        Returns:
            Tuple of (frames tensor, target tensor or None).
        """
        frames_dir = sample_dir / "frames"
        if not frames_dir.exists():
            raise ValueError(f"Frames directory not found: {frames_dir}")

        # Load frames - 匹配所有png图片，不再限制文件名
        frame_files = sorted(frames_dir.glob("*.png"))
        if len(frame_files) < 2:
            raise ValueError(
                f"Not enough frames: {len(frame_files)} < 2 (minimum required)"
            )
        if len(frame_files) > self.max_frames:
            print(f"Warning: Found {len(frame_files)} frames, using first {self.max_frames}")
            frame_files = frame_files[:self.max_frames]

        # Load all available frames (up to max_frames)
        frames = []
        target_size = None
        
        # 自动统一所有图片尺寸
        for i, f in enumerate(frame_files):
            img = Image.open(f).convert("RGB")
            
            # 以第一张图的尺寸为标准
            if target_size is None:
                target_size = img.size
                print(f"Auto-resizing all frames to: {target_size} (width x height)")
            
            # 统一尺寸
            if img.size != target_size:
                img = img.resize(target_size, Image.Resampling.LANCZOS)
            
            frames.append(self.to_tensor(img))

        frames = torch.stack(frames, dim=0)  # (N, 3, H, W)

        # Load target if exists
        target = None
        target_path = sample_dir / "target.png"
        if target_path.exists():
            target_img = Image.open(target_path).convert("RGB")
            target = self.to_tensor(target_img)

        return frames, target

    @torch.no_grad()
    def process_sample(
        self,
        sample_dir: Path,
        output_dir: Path | None = None,
    ) -> dict:
        """Process a single sample.

        Args:
            sample_dir: Path to sample directory.
            output_dir: Optional output directory for saving results.

        Returns:
            Dictionary with output tensor and metrics.
        """
        # Load data
        frames, target = self.load_sample(sample_dir)
        frames = frames.unsqueeze(0).to(self.device)  # (1, N, 3, H, W)

        # Inference
        result = self.model(frames)
        output = result["output"]  # (1, 3, H, W)

        # Compute metrics if target available
        metrics = {}
        if target is not None:
            target = target.unsqueeze(0).to(self.device)
            metrics["psnr"] = compute_psnr(output, target).item()
            metrics["ssim"] = compute_ssim(output, target).item()

        # Save output
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

            # Save output image
            output_img = output[0].cpu().clamp(0, 1)
            output_img = transforms.ToPILImage()(output_img)
            output_img.save(output_dir / "output.png")

            # Save comparison if target available
            if target is not None:
                # Input (middle frame)
                mid = frames.shape[1] // 2
                input_img = frames[0, mid].cpu().clamp(0, 1)
                input_img = transforms.ToPILImage()(input_img)
                input_img.save(output_dir / "input.png")

                # Target
                target_img = target[0].cpu().clamp(0, 1)
                target_img = transforms.ToPILImage()(target_img)
                target_img.save(output_dir / "target.png")

        return {
            "output": output.cpu(),
            "metrics": metrics,
        }

    def process_directory(
        self,
        input_dir: Path,
        output_dir: Path,
        max_samples: int | None = None,
    ) -> dict:
        """Process all samples in a directory.

        Args:
            input_dir: Directory containing sample subdirectories.
            output_dir: Output directory for results.
            max_samples: Maximum number of samples to process.

        Returns:
            Dictionary with aggregate metrics.
        """
        # Find all sample directories
        sample_dirs = sorted([
            d for d in input_dir.iterdir()
            if d.is_dir() and (d / "frames").exists()
        ])

        if max_samples is not None:
            sample_dirs = sample_dirs[:max_samples]

        if not sample_dirs:
            raise ValueError(f"No valid samples found in {input_dir}")

        print(f"Processing {len(sample_dirs)} samples...")

        all_psnr = []
        all_ssim = []

        for sample_dir in tqdm(sample_dirs):
            sample_output = output_dir / sample_dir.name
            result = self.process_sample(sample_dir, sample_output)

            if result["metrics"]:
                all_psnr.append(result["metrics"]["psnr"])
                all_ssim.append(result["metrics"]["ssim"])

        # Aggregate metrics
        metrics = {}
        if all_psnr:
            metrics["avg_psnr"] = sum(all_psnr) / len(all_psnr)
            metrics["avg_ssim"] = sum(all_ssim) / len(all_ssim)
            metrics["min_psnr"] = min(all_psnr)
            metrics["max_psnr"] = max(all_psnr)

        return metrics


def main():
    parser = argparse.ArgumentParser(
        description="MFIR - Multi-Frame Image Restoration (model auto-downloaded from HuggingFace)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Input sample directory or parent directory",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="outputs",
        help="Output directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device (cuda or cpu)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to process (for batch mode)",
    )

    args = parser.parse_args()

    # Check inputs
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input not found: {input_path}")
        return

    output_path = Path(args.output)

    # Create inference pipeline (model downloaded automatically)
    pipeline = MFSRInference(args.device)

    # Check if input is single sample or directory
    if (input_path / "frames").exists():
        # Single sample
        print(f"Processing single sample: {input_path}")
        result = pipeline.process_sample(input_path, output_path)

        if result["metrics"]:
            print(f"\nMetrics:")
            print(f"  PSNR: {result['metrics']['psnr']:.2f} dB")
            print(f"  SSIM: {result['metrics']['ssim']:.4f}")

        print(f"\nOutput saved to: {output_path}")

    else:
        # Batch processing
        print(f"Processing directory: {input_path}")
        metrics = pipeline.process_directory(
            input_dir=input_path,
            output_dir=output_path,
            max_samples=args.max_samples,
        )

        if metrics:
            print(f"\nAggregate Metrics:")
            print(f"  Avg PSNR: {metrics['avg_psnr']:.2f} dB")
            print(f"  Avg SSIM: {metrics['avg_ssim']:.4f}")
            print(f"  PSNR Range: [{metrics['min_psnr']:.2f}, {metrics['max_psnr']:.2f}]")

        print(f"\nOutputs saved to: {output_path}")


if __name__ == "__main__":
    main()