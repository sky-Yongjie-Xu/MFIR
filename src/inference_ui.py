"""Gradio web interface for MFSR model inference.

This module provides a web UI for testing the feature fusion model
with custom input images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms

import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.feature_fusion_model_inference import (
    FeatureFusionModel,
    FeatureFusionConfig,
)
from src.model.metrics import compute_ssim


# HuggingFace model configuration
HF_REPO_ID = "marduk-ra/MFIR"
HF_MODEL_FILENAME = "temporal_fusion_model.pth"


def select_best_reference_single(
    frames: torch.Tensor,
    method: str = "psnr",
) -> tuple[int, float]:
    """Select the best reference frame for inference.

    For metrics like PSNR, MSE, SSIM, we compare each frame against
    the mean of all frames to find the most representative one.

    Args:
        frames: Input frames (1, N, C, H, W).
        method: Selection method ("psnr", "mse", "ssim", "sharpness", "contrast").

    Returns:
        Tuple of (best frame index, score).
    """
    N = frames.shape[1]
    best_idx = 0

    if method in ("psnr", "mse", "ssim"):
        # Compare each frame against the mean of all frames
        mean_frame = frames[0].mean(dim=0)  # (C, H, W)

        if method == "psnr":
            # Higher PSNR = better
            best_score = float("-inf")
            for n in range(N):
                frame = frames[0, n]
                mse = ((frame - mean_frame) ** 2).mean().item()
                if mse < 1e-10:
                    psnr = 100.0
                else:
                    psnr = 10 * np.log10(1.0 / mse)
                if psnr > best_score:
                    best_score = psnr
                    best_idx = n

        elif method == "mse":
            # Lower MSE = better, so we negate for comparison
            best_score = float("inf")
            for n in range(N):
                frame = frames[0, n]
                mse = ((frame - mean_frame) ** 2).mean().item()
                if mse < best_score:
                    best_score = mse
                    best_idx = n

        elif method == "ssim":
            # Higher SSIM = better
            best_score = float("-inf")
            for n in range(N):
                frame = frames[0, n]
                ssim_val = compute_ssim(
                    frame.unsqueeze(0), mean_frame.unsqueeze(0)
                ).item()
                if ssim_val > best_score:
                    best_score = ssim_val
                    best_idx = n
    else:
        # Sharpness or contrast based methods
        best_score = float("-inf")
        for n in range(N):
            frame = frames[0, n]  # (C, H, W)

            if method == "sharpness":
                # Laplacian variance - higher = sharper
                gray = 0.299 * frame[0] + 0.587 * frame[1] + 0.114 * frame[2]
                laplacian_kernel = torch.tensor(
                    [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                    dtype=frame.dtype,
                    device=frame.device,
                ).view(1, 1, 3, 3)
                gray_4d = gray.unsqueeze(0).unsqueeze(0)
                laplacian = torch.nn.functional.conv2d(gray_4d, laplacian_kernel, padding=1)
                score = laplacian.var().item()

            elif method == "contrast":
                # Standard deviation - higher = more contrast
                score = frame.std().item()

            else:
                score = 0.0

            if score > best_score:
                best_score = score
                best_idx = n

    return best_idx, best_score


# Global state
class ModelState:
    """Global state for loaded model."""

    model: FeatureFusionModel | None = None
    device: str = "cpu"
    use_amp: bool = False


state = ModelState()


def get_model_status() -> str:
    """Get current model status string."""
    if state.model is None:
        return "Model not loaded"
    return f"Model loaded ({state.device})"


def load_model(device: str, use_amp: bool = False) -> str:
    """Load model from HuggingFace Hub.

    Args:
        device: Device to load model on ('cuda' or 'cpu').
        use_amp: Whether to use automatic mixed precision.

    Returns:
        Status message.
    """
    # Check CUDA availability
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        gr.Warning("CUDA not available, falling back to CPU")

    try:
        # Download checkpoint from HuggingFace
        checkpoint_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_MODEL_FILENAME,
        )

        # Load checkpoint
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Get config from checkpoint
        config_dict = ckpt["config"]
        if isinstance(config_dict, dict):
            config_dict = config_dict.copy()
        elif hasattr(config_dict, "to_dict"):
            config_dict = config_dict.to_dict()
        else:
            config_dict = vars(config_dict)

        # Remove training-only fields, add inference fields
        config_dict.pop("input_frames", None)
        if "max_frames" not in config_dict:
            config_dict["max_frames"] = 16

        config = FeatureFusionConfig.from_dict(config_dict)
        model = FeatureFusionModel(config)

        # Load weights
        model.load_state_dict_with_compatibility(ckpt["state_dict"])

        model.to(device)
        model.eval()

        state.model = model
        state.device = device
        state.use_amp = use_amp

        amp_str = "FP16" if use_amp else "FP32"
        return f"Model loaded ({device}, {amp_str})"

    except Exception as e:
        return f"Loading error: {e}"


def preprocess_images(
    images: list[tuple[np.ndarray, str]] | None,
    target_size: int = 128,
) -> tuple[torch.Tensor, dict[str, Any]] | tuple[None, None]:
    """Preprocess input images to tensor with aspect ratio preservation.

    Images are resized so the long edge equals target_size, then padded
    to a square using reflect padding.

    Args:
        images: List of (image_array, filename) tuples from Gradio Gallery.
        target_size: Target size for the long edge.

    Returns:
        Tuple of:
            - Tensor of shape (1, N, 3, target_size, target_size)
            - Preprocessing info dict with keys:
                - original_size: (width, height) of first image
                - resized_size: (width, height) after resize, before padding
                - padding: (pad_left, pad_top, pad_right, pad_bottom)
        Or (None, None) if no images.
    """
    if not images:
        return None, None

    frames = []
    preprocess_info = None

    for idx, img_data in enumerate(images):
        # Gradio Gallery returns (filepath, None) or numpy array
        if isinstance(img_data, tuple):
            img_path = img_data[0]
            if isinstance(img_path, str):
                img = Image.open(img_path).convert("RGB")
            else:
                img = Image.fromarray(img_path).convert("RGB")
        elif isinstance(img_data, np.ndarray):
            img = Image.fromarray(img_data).convert("RGB")
        else:
            img = Image.open(img_data).convert("RGB")

        orig_w, orig_h = img.size

        # Calculate new size: long edge = target_size, preserve aspect ratio
        if orig_w >= orig_h:
            new_w = target_size
            new_h = int(orig_h * target_size / orig_w)
        else:
            new_h = target_size
            new_w = int(orig_w * target_size / orig_h)

        # Resize image
        img_resized = img.resize((new_w, new_h), Image.LANCZOS)

        # Convert to tensor
        tensor = transforms.ToTensor()(img_resized)  # (3, new_h, new_w)

        # Calculate padding to make square
        pad_h = target_size - new_h
        pad_w = target_size - new_w

        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        # Apply reflect padding
        # torch.nn.functional.pad expects (left, right, top, bottom) for 2D
        tensor_padded = torch.nn.functional.pad(
            tensor,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="reflect",
        )

        frames.append(tensor_padded)

        # Store preprocessing info from first image (assume all images same size)
        if idx == 0:
            preprocess_info = {
                "original_size": (orig_w, orig_h),
                "resized_size": (new_w, new_h),
                "padding": (pad_left, pad_top, pad_right, pad_bottom),
            }

    # Stack frames: (N, 3, H, W)
    frames_tensor = torch.stack(frames, dim=0)

    # Add batch dimension: (1, N, 3, H, W)
    return frames_tensor.unsqueeze(0), preprocess_info


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert tensor (C, H, W) to PIL Image."""
    img_np = tensor.cpu().numpy()
    img_np = np.transpose(img_np, (1, 2, 0))  # (H, W, 3)
    img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(img_np)


def postprocess_output(
    tensor: torch.Tensor,
    preprocess_info: dict[str, Any],
) -> Image.Image:
    """Remove padding from output tensor and convert to PIL Image.

    Args:
        tensor: Output tensor (C, H, W) or (1, C, H, W).
        preprocess_info: Dict with padding info from preprocess_images.

    Returns:
        PIL Image with padding removed.
    """
    # Handle batch dimension
    if tensor.dim() == 4:
        tensor = tensor[0]

    # Get padding values
    pad_left, pad_top, pad_right, pad_bottom = preprocess_info["padding"]
    new_w, new_h = preprocess_info["resized_size"]

    # Crop to remove padding
    # tensor shape: (C, H, W)
    _, H, W = tensor.shape
    cropped = tensor[
        :,
        pad_top : H - pad_bottom if pad_bottom > 0 else H,
        pad_left : W - pad_right if pad_right > 0 else W,
    ]

    return tensor_to_pil(cropped)


def process_images(
    images: list[tuple[np.ndarray, str]] | None,
    image_size: int = 128,
    ref_method: str = "psnr",
    blend_ratio: float = 0.0,
) -> tuple[Image.Image | None, Image.Image | None, str]:
    """Process input images through the model.

    Args:
        images: List of input images from Gradio Gallery.
        image_size: Target size for the long edge (128, 256, 512, or 1024).
        ref_method: Reference selection method ("psnr", "mse", "ssim") or frame number ("0"-"7").
        blend_ratio: Blend between model output and reference frame (0-1).

    Returns:
        Tuple of (reference frame image, output image, info text).
    """
    if state.model is None:
        gr.Warning("Model not loaded. Please load the model first.")
        return None, None, ""

    if not images:
        gr.Warning("Please upload at least 2 images.")
        return None, None, ""

    try:
        # Preprocess images
        frames, preprocess_info = preprocess_images(images, target_size=image_size)
        if frames is None:
            return None, None, ""

        frames = frames.to(state.device)

        # Build info string with preprocessing details
        orig_w, orig_h = preprocess_info["original_size"]
        new_w, new_h = preprocess_info["resized_size"]
        pad_left, pad_top, pad_right, pad_bottom = preprocess_info["padding"]
        preprocess_str = (
            f"Input: {orig_w}x{orig_h} -> Resized: {new_w}x{new_h} -> "
            f"Padded: {image_size}x{image_size} (pad: L{pad_left} T{pad_top} R{pad_right} B{pad_bottom})"
        )

        # Select reference frame
        if ref_method.isdigit():
            # Manual frame selection
            ref_idx = int(ref_method)
            if ref_idx >= frames.shape[1]:
                ref_idx = 0
                gr.Warning(f"Frame {ref_method} does not exist, using Frame 0.")
            ref_info = f"Manually selected: Frame {ref_idx}\n{preprocess_str}"
        else:
            # Automatic metric-based selection
            ref_idx, score = select_best_reference_single(frames, method=ref_method)
            ref_info = f"Automatically selected: Frame {ref_idx} ({ref_method.upper()}: {score:.4f})\n{preprocess_str}"

        # Get reference frame image (with crop to show actual content)
        ref_frame_tensor = frames[0, ref_idx]  # (3, H, W)
        ref_frame_pil = postprocess_output(ref_frame_tensor, preprocess_info)

        # Inference
        with torch.no_grad():
            if state.device == "cuda" and state.use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    result = state.model(frames, ref_idx=ref_idx)
            else:
                result = state.model(frames, ref_idx=ref_idx)

        output = result["output"]

        # Blend with reference frame if requested
        if blend_ratio > 0:
            output = (1 - blend_ratio) * output + blend_ratio * ref_frame_tensor.unsqueeze(0)

        # Crop output to remove padding
        output_pil = postprocess_output(output, preprocess_info)

        # Clean up intermediate tensors to free VRAM
        del result, output, frames
        if state.device == "cuda":
            torch.cuda.empty_cache()

        return ref_frame_pil, output_pil, ref_info

    except Exception as e:
        gr.Warning(f"Processing error: {e}")
        return None, None, ""


def process_all_frames(
    images: list[tuple[np.ndarray, str]] | None,
    image_size: int = 128,
) -> list[Image.Image] | None:
    """Process input images using each frame as reference.

    Args:
        images: List of input images from Gradio Gallery.
        image_size: Target size for the long edge.

    Returns:
        List of output images, one per reference frame.
    """
    if state.model is None:
        gr.Warning("Model not loaded. Please load the model first.")
        return None

    if not images:
        gr.Warning("Please upload at least 2 images.")
        return None

    try:
        # Preprocess images
        frames, preprocess_info = preprocess_images(images, target_size=image_size)
        if frames is None:
            return None

        frames = frames.to(state.device)
        N = frames.shape[1]

        outputs = []
        with torch.no_grad():
            for ref_idx in range(N):
                if state.device == "cuda" and state.use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        result = state.model(frames, ref_idx=ref_idx)
                else:
                    result = state.model(frames, ref_idx=ref_idx)

                output = result["output"]
                # Crop output to remove padding
                output_pil = postprocess_output(output, preprocess_info)
                outputs.append(output_pil)

                # Clean up intermediate tensors to free VRAM
                del result, output
                if state.device == "cuda":
                    torch.cuda.empty_cache()

        return outputs

    except Exception as e:
        gr.Warning(f"Processing error: {e}")
        return None


def create_ui() -> gr.Blocks:
    """Create and return the Gradio interface."""

    with gr.Blocks(title="MFIR") as demo:
        gr.Markdown("# MFIR - Multi-Frame Image Restoration")
        gr.Markdown("Combine multiple low-quality frames to obtain a high-quality image.")

        # Block 1: Model Loading
        with gr.Group():
            gr.Markdown("## 1. Model Loading")

            with gr.Row():
                device_radio = gr.Radio(
                    choices=["cuda", "cpu"],
                    value="cuda" if torch.cuda.is_available() else "cpu",
                    label="Device",
                )
                use_amp_checkbox = gr.Checkbox(
                    value=False,
                    label="Use AMP (FP16)",
                    info="Off = better quality, On = faster",
                )
                image_size_dropdown = gr.Dropdown(
                    choices=[128, 256, 512, 1024],
                    value=256,
                    label="Long Edge Size",
                    info="Long edge resized to this, aspect ratio preserved",
                )

            load_btn = gr.Button("Load Model", variant="primary")

            status_text = gr.Textbox(
                value=get_model_status(),
                label="Status",
                interactive=False,
            )

        # Block 2: Input Images
        with gr.Group():
            gr.Markdown("## 2. Input Images")

            input_gallery = gr.Gallery(
                label="Upload Frames (2-16 images)",
                show_label=True,
                columns=4,
                rows=2,
                height="auto",
                object_fit="scale-down",
                preview=True,
            )

            input_info = gr.Markdown("*No images uploaded yet. Upload multiple frames (2-16).*")

        # Block 3: Process and Output
        with gr.Group():
            gr.Markdown("## 3. Result")

            with gr.Row():
                ref_method_dropdown = gr.Dropdown(
                    choices=[
                        ("PSNR (Peak Signal-to-Noise Ratio)", "psnr"),
                        ("MSE (Mean Squared Error)", "mse"),
                        ("SSIM (Structural Similarity)", "ssim"),
                    ] + [(f"Frame {i}", str(i)) for i in range(16)],
                    value="psnr",
                    label="Reference Method",
                    info="Metric for auto-selection or manual frame (0-15)",
                    interactive=True,
                )
                blend_ratio_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.0,
                    step=0.05,
                    label="Blend Ratio",
                    info="0=model output, 1=reference frame",
                )

            process_btn = gr.Button("Restore Image", variant="primary", size="lg")

            ref_info_text = gr.Textbox(
                label="Selected Reference",
                interactive=False,
                visible=True,
            )

            with gr.Row():
                ref_frame_image = gr.Image(
                    label="Reference Frame",
                    type="pil",
                    show_label=True,
                )
                output_image = gr.Image(
                    label="Model Output",
                    type="pil",
                    show_label=True,
                )

        # Block 4: Process All Frames
        with gr.Group():
            gr.Markdown("## 4. Process All Frames")
            gr.Markdown("*Generate outputs using each frame as reference.*")

            process_all_btn = gr.Button("Process All Frames", variant="secondary", size="lg")

            all_outputs_gallery = gr.Gallery(
                label="All Outputs (Ref 0, 1, 2, ...)",
                show_label=True,
                columns=4,
                rows=2,
                height="auto",
                object_fit="scale-down",
                preview=True,
            )

        gr.Markdown("""
        ---
        **Author:** Veli Karaarslan | [GitHub](https://github.com/allcodernet/MFIR) | [HuggingFace](https://huggingface.co/marduk-ra/MFIR)
        """)

        # Event handlers
        def update_input_info(images):
            if not images:
                return "*No images uploaded yet. Upload multiple frames (2-16).*"
            n = len(images)
            if n < 2:
                return f"**{n} frame uploaded** - Need at least 2 frames"
            if n > 16:
                return f"**{n} frames uploaded** - Maximum 16 frames supported!"
            return f"**{n} frames uploaded**"

        load_btn.click(
            fn=load_model,
            inputs=[device_radio, use_amp_checkbox],
            outputs=status_text,
        )

        input_gallery.change(
            fn=update_input_info,
            inputs=input_gallery,
            outputs=input_info,
        )

        process_btn.click(
            fn=process_images,
            inputs=[input_gallery, image_size_dropdown, ref_method_dropdown, blend_ratio_slider],
            outputs=[ref_frame_image, output_image, ref_info_text],
        )

        process_all_btn.click(
            fn=process_all_frames,
            inputs=[input_gallery, image_size_dropdown],
            outputs=all_outputs_gallery,
        )

    return demo


def main():
    """Run the Gradio interface."""
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )


if __name__ == "__main__":
    main()
