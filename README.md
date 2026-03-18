# MFIR - 多帧图像修复

基于 PyTorch 的深度学习模型，通过时序融合和特征级对齐实现多帧图像修复。MFIR 对齐并融合多个退化帧的特征，生成高质量的修复图像。

## 示例

**输入帧（5张退化图像）：**

<p>
  <img src="photos/inputs/input1.png" width="150" />
  <img src="photos/inputs/input2.png" width="150" />
  <img src="photos/inputs/input3.png" width="150" />
  <img src="photos/inputs/input4.png" width="150" />
  <img src="photos/inputs/input5.png" width="150" />
</p>

**输出（修复后）：**

<img src="photos/output.png" width="400" />

*5个退化输入帧融合成单个高质量输出。*

## 工作原理

传统的单图像修复在处理严重退化的图像时效果不佳，因为信息已经永久丢失。MFIR 通过组合同一场景的多个帧的信息来解决这个问题——每一帧捕获略有不同的细节，模型学习从每一帧中提取并合并最佳部分。

### 架构


```
Input Frames (B, N, 3, H, W)
         |
         v
┌─────────────────────┐
│   Shared Encoder    │  Extract features from each frame
│   (ResNet-style)    │  using shared weights
└─────────────────────┘
         |
         v
   (B, N, 256, H/4, W/4)
         |
         v
┌─────────────────────┐
│     Deformable      │  Align all frames to a reference
│     Alignment       │  using learned spatial offsets
└─────────────────────┘
         |
         v
┌─────────────────────┐
│  Temporal Attention │  Fuse aligned features using
│      Fusion         │  multi-head attention
└─────────────────────┘
         |
         v
   (B, 256, H/4, W/4)
         |
         v
┌─────────────────────┐
│      Decoder        │  Reconstruct the output image
│   (PixelShuffle)    │  with progressive upsampling
└─────────────────────┘
         |
         v
   Output (B, 3, H, W)
```

### Core Components

**1. Shared Encoder**
- Multi-scale feature extraction with residual blocks
- 4x spatial downsampling (H, W) -> (H/4, W/4)
- Processes each frame independently with shared weights

**2. Deformable Alignment Module**
- Aligns each frame's features to the reference frame
- Uses cascaded deformable convolutions (3 layers)
- Learns spatial offsets to handle motion/misalignment between frames
- More robust than optical flow for heavily degraded inputs

**3. Temporal Attention Fusion**
- Fuses aligned features using multi-head attention (4 heads)
- Reference frame acts as query, all frames as key/value
- Learns which frames contribute most at each spatial location
- Supports dynamic frame count (2-16) via temporal embedding interpolation

**4. Decoder**
- Progressive upsampling with PixelShuffle (2 stages, 4x total)
- Residual blocks for refinement
- Outputs restored image in [0, 1] range

### Key Features

- **Dynamic Frame Support**: Accepts 2-16 input frames at runtime
- **Feature-Level Alignment**: More robust to heavy degradation than pixel-space methods
- **Attention-Based Fusion**: Adaptively weights frame contributions per-pixel
- **End-to-End Training**: All components jointly optimized

## Requirements

- Python 3.13+
- PyTorch with CUDA support (GPU recommended for faster inference)
- CPU inference is supported but slower

## Installation

```bash
# Clone the repository
git clone https://github.com/allcodernet/MFIR.git
cd MFIR

# Install dependencies
pip install uv
uv sync
```

## Usage

### Web Interface (Gradio)

```bash
uv run src/inference_ui.py
```

Then open `http://localhost:7860` in your browser.

Features:
- Upload 2-16 input frames
- Automatic or manual reference frame selection
- Multiple selection methods: PSNR, MSE, SSIM, Sharpness, Contrast
- Adjustable output size (128, 256, 512, 1024)
- Blend ratio control between model output and reference

### CLI Inference

Model is automatically downloaded from HuggingFace Hub.

```bash
# Single sample
uv run src/inference.py --input path/to/sample_dir

# Batch processing
uv run src/inference.py --input path/to/dataset --output results/

# With specific device
uv run src/inference.py --input path/to/sample_dir --device cuda
```

Sample directory structure:
```
sample_dir/
├── frames/
│   ├── frame_000.png
│   ├── frame_001.png
│   └── ...
└── target.png  (optional, for metrics)
```

## Model Weights

Model weights are hosted on [Hugging Face Hub](https://huggingface.co/marduk-ra/MFIR) and automatically downloaded when running inference scripts.

```python
from huggingface_hub import hf_hub_download

checkpoint = hf_hub_download(
    repo_id="marduk-ra/MFIR",
    filename="temporal_fusion_model.pth"
)
```

Try the live demo: [HuggingFace Space](https://huggingface.co/spaces/marduk-ra/MFIR)

## Project Structure

```
MFIR/
├── src/
│   ├── model/
│   │   ├── feature_fusion_model_inference.py  # Model architecture
│   │   ├── metrics.py                         # PSNR, SSIM computation
│   │   └── __init__.py
│   ├── inference.py       # CLI inference
│   └── inference_ui.py    # Gradio web interface
├── photos/                # Example images
│   ├── inputs/            # Sample input frames
│   └── output.png         # Sample output
├── LICENSE
└── README.md
```

## Technical Details

| Parameter | Value |
|-----------|-------|
| Input Channels | 3 (RGB) |
| Max Frames | 16 |
| Encoder Channels | [64, 128, 256] |
| Deformable Groups | 8 |
| Attention Heads | 4 |
| Fusion Type | Attention (default) or Adaptive |

## Training

The model was trained on a custom dataset with the following specifications:

**Dataset:**
- 16,000 high-resolution source images
- Each image was used to generate 8 degraded input frames
- Multi-scale training: 128, 256, 512, and 1024 pixel resolutions

**Degradation Pipeline:**
- Random spatial shifts (simulating camera shake)
- Motion blur with varying kernel sizes and directions
- Gaussian and Poisson noise with random intensity

**Training Configuration:**
- Total epochs: 150 (progressive training)
- Optimizer: AdamW
- Loss: L1 + Perceptual (VGG) + SSIM + Color Correction

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

**Veli Karaarslan** - 2026

## Citation

If you use this work in your research, please cite:

```bibtex
@software{karaarslan2026mfir,
  author = {Karaarslan, Veli},
  title = {MFIR: Multi-Frame Image Restoration},
  year = {2026},
  url = {https://github.com/allcodernet/MFIR}
}
```
