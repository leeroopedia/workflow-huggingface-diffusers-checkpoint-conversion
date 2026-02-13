# Diffusers Checkpoint Conversion

> Convert diffusion model checkpoints from original formats into the standardized Hugging Face Diffusers format.

## Overview

### What is this?

A toolkit for converting diffusion model weight files between different formats. When researchers release new models, they often use custom naming conventions and file structures that aren't directly compatible with the Hugging Face Diffusers library. This project bridges that gap by providing auto-detection, conversion, and validation tools.

### Why use this?

Model checkpoints from research releases, CivitAI, and other sources come in monolithic `.safetensors` or `.ckpt` files with non-standard weight naming. To use them with Diffusers (and benefit from its memory optimization, scheduling, and pipeline features), you need to remap weight names, reshape tensors, split components, and generate configuration files. This toolkit automates that entire process.

### When to use this?

Use this when you need to:

- Convert a community checkpoint (e.g., from CivitAI) to use with Diffusers
- Convert a research model release into the standardized multi-directory format
- Load a monolithic checkpoint file on-the-fly without full conversion
- Merge LoRA weights into a base model
- Validate that a conversion preserved model behavior

**Example use cases:**
- Converting a FLUX.1 checkpoint downloaded from the original release
- Loading a Stable Diffusion XL `.safetensors` file from a community model hub
- Converting Wan video model weights into Diffusers-compatible format
- Merging a LoRA adapter into a base SD 1.5 model

---

## Quick Start

### Prerequisites

- Python 3.10+
- GPU recommended for validation (conversion itself runs on CPU)
- Sufficient disk space for model weights (varies by model, typically 2-10 GB)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-diffusers-checkpoint-conversion.git
cd workflow-huggingface-diffusers-checkpoint-conversion
pip install -r requirements.txt
```

### Basic Usage

```bash
# Auto-detect and convert a checkpoint
python scripts/convert.py \
    --checkpoint_path model.safetensors \
    --output_path ./converted_model

# Identify a checkpoint without converting
python scripts/identify.py --checkpoint_path model.safetensors

# Load directly without full conversion (quick usage)
python scripts/load_single_file.py \
    --checkpoint_path model.safetensors \
    --output_path ./model

# List all supported model types
python scripts/convert.py --list
```

---

## Project Structure

```
workflow-huggingface-diffusers-checkpoint-conversion/
├── README.md
├── requirements.txt
├── config/
│   └── supported_models.yaml      # Model architecture configurations
├── src/
│   ├── detection/
│   │   ├── __init__.py
│   │   └── identifier.py          # Format detection and type inference
│   ├── converters/
│   │   ├── __init__.py
│   │   ├── base.py                # Abstract base converter class
│   │   ├── registry.py            # Model type -> converter dispatch
│   │   ├── stable_diffusion.py    # SD 1.x / 2.x converter
│   │   ├── sdxl.py                # SDXL converter
│   │   ├── flux.py                # FLUX.1 converter
│   │   ├── sd3.py                 # SD3 / SD3.5 converter
│   │   ├── wan.py                 # Wan video model converter
│   │   └── lora.py                # LoRA merge utility
│   ├── loaders/
│   │   ├── __init__.py
│   │   └── single_file_loader.py  # On-the-fly from_single_file loading
│   └── utils/
│       ├── __init__.py
│       ├── io_helpers.py           # Download and save utilities
│       └── validation.py           # Conversion validation
├── scripts/
│   ├── convert.py                  # Main conversion entry point
│   ├── identify.py                 # Checkpoint identification
│   ├── load_single_file.py         # Direct single-file loading
│   ├── merge_lora.py               # LoRA weight merging
│   └── validate.py                 # Post-conversion validation
├── tests/
│   ├── test_detection.py           # Format detection tests
│   └── test_registry.py            # Converter registry tests
└── .gitignore
```

**Why this structure?** Checkpoint conversion is a multi-stage data processing pipeline: detect format, select converter, execute weight mapping, validate output. The code is organized to mirror these stages (`detection/`, `converters/`, `loaders/`, `utils/`), with each converter module encapsulating the architecture-specific logic for one model family. Entry points in `scripts/` expose each stage independently so users can run the full pipeline or individual steps.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--checkpoint_path` | Path to the source checkpoint file | (required) |
| `--output_path` | Directory for the converted model | (required) |
| `--model_type` | Architecture type (auto-detected if omitted) | auto |
| `--dtype` | Target precision: fp16, bf16, fp32 | original |
| `--scheduler_type` | Scheduler for SD v1/v2: pndm, ddim, euler, etc. | pndm |
| `--prediction_type` | epsilon or v_prediction (for SD) | auto |
| `--extract_ema` | Extract EMA weights from SD checkpoints | false |
| `--validate` | Run inference validation after conversion | false |

### Supported Model Types

| Model Type | Description | Diffusers Script |
|-----------|-------------|-----------------|
| `stable_diffusion_v1` | SD 1.4, 1.5, community fine-tunes | `convert_original_stable_diffusion_to_diffusers.py` |
| `stable_diffusion_v2` | SD 2.0, 2.1 | `convert_original_stable_diffusion_to_diffusers.py` |
| `stable_diffusion_xl_base` | SDXL Base 1.0 | `convert_stable_diffusion_xl_to_diffusers.py` |
| `flux` | FLUX.1 Schnell, Dev | `convert_flux_to_diffusers.py` |
| `sd3` | Stable Diffusion 3 / 3.5 | `convert_sd3_to_diffusers.py` |
| `wan` | Wan T2V, I2V, VACE, Animate | `convert_wan_to_diffusers.py` |
| `hunyuan_video` | HunyuanVideo | `convert_hunyuan_video_to_diffusers.py` |
| `cogvideox` | CogVideoX | `convert_cogvideox_to_diffusers.py` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Identify the Checkpoint

Before converting, identify the model architecture:

```bash
python scripts/identify.py --checkpoint_path model.safetensors --verbose
```

Output:
```
Checkpoint Analysis: model.safetensors
============================================================
  Model Type:     flux
  File Format:    .safetensors
  State Dict Keys: 392
  Inpainting:     False
  Converter:      FLUX.1 (Schnell, Dev, variants)
  Script:         convert_flux_to_diffusers.py
```

#### 2. Convert the Checkpoint

Run the full conversion:

```bash
python scripts/convert.py \
    --checkpoint_path model.safetensors \
    --output_path ./converted_model \
    --dtype fp16
```

For Stable Diffusion v1/v2 checkpoints with specific options:

```bash
python scripts/convert.py \
    --checkpoint_path sd15.ckpt \
    --output_path ./sd15_diffusers \
    --model_type stable_diffusion_v1 \
    --scheduler_type euler \
    --extract_ema
```

#### 3. Quick Load (No Conversion)

For quick usage without saving a converted copy:

```bash
python scripts/load_single_file.py \
    --checkpoint_path model.safetensors \
    --pipeline_class StableDiffusionXLPipeline \
    --output_path ./model \
    --dtype fp16
```

#### 4. Merge LoRA Weights

```bash
python scripts/merge_lora.py \
    --base_model_path stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --lora_path my_lora.safetensors \
    --output_path ./merged_model \
    --alpha 0.75
```

#### 5. Validate the Conversion

```bash
python scripts/validate.py --model_path ./converted_model
```

### Advanced Options

#### Programmatic Usage

```python
from src.detection import identify_checkpoint_format
from src.converters.flux import convert_flux
from src.loaders import load_pipeline_from_single_file

# Detect format
info = identify_checkpoint_format("model.safetensors")
print(info["model_type"])  # "flux"

# Convert
convert_flux(
    checkpoint_path="model.safetensors",
    output_path="./converted",
    dtype="bf16",
)

# Or load directly
pipe = load_pipeline_from_single_file(
    checkpoint_path="model.safetensors",
    torch_dtype=torch.float16,
)
```

#### Environment Variables

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | Hugging Face token for gated model downloads |
| `HF_HOME` | Custom Hugging Face cache directory |
| `CUDA_VISIBLE_DEVICES` | GPU selection for validation |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project uses standard Python formatting conventions with type hints on all function signatures.

---

## References

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers) - Source library
- [Diffusers Loading Guide](https://huggingface.co/docs/diffusers/using-diffusers/loading) - Official documentation
- [Single File Loading](https://huggingface.co/docs/diffusers/using-diffusers/other-formats) - from_single_file docs

---

## License

Apache License 2.0 - Same as the Hugging Face Diffusers library.
