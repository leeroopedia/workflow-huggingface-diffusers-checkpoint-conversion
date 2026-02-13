"""
Converter for LoRA safetensor files.

Merges LoRA weights from a safetensors file into a base diffusion model
and saves the combined pipeline, or converts LoRA format between
different conventions.
"""

import logging
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load_file

logger = logging.getLogger(__name__)

LORA_PREFIX_UNET = "lora_unet"
LORA_PREFIX_TEXT_ENCODER = "lora_te"


def merge_lora_into_pipeline(
    base_model_path: str,
    lora_path: str,
    output_path: str,
    alpha: float = 0.75,
    device: str = "cpu",
    lora_prefix_unet: str = LORA_PREFIX_UNET,
    lora_prefix_text_encoder: str = LORA_PREFIX_TEXT_ENCODER,
) -> Path:
    """Merge LoRA weights into a base Stable Diffusion pipeline.

    This loads the base model, applies the LoRA delta weights scaled
    by alpha, and saves the merged result as a standard pipeline.

    Args:
        base_model_path: Path or HF model ID of the base pipeline.
        lora_path: Path to the LoRA safetensors file.
        output_path: Directory where the merged pipeline will be saved.
        alpha: Merge ratio for LoRA weights (0.0 = no LoRA, 1.0 = full).
        device: Device for computation ("cpu" or "cuda").
        lora_prefix_unet: Key prefix for UNet LoRA layers.
        lora_prefix_text_encoder: Key prefix for text encoder LoRA layers.

    Returns:
        Path to the output directory.
    """
    from diffusers import StableDiffusionPipeline

    logger.info("Loading base model from %s", base_model_path)
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model_path, torch_dtype=torch.float32
    )
    pipe = pipe.to(device)

    logger.info("Loading LoRA weights from %s (alpha=%.2f)", lora_path, alpha)
    lora_state_dict = load_file(lora_path)

    visited: list[str] = []

    for key in lora_state_dict:
        if ".alpha" in key or key in visited:
            continue

        if "lora_down" in key:
            up_key = key.replace("lora_down", "lora_up")
            model_key = key.split(".lora_down")[0]

            # Determine target module (UNet or text encoder)
            if model_key.startswith(lora_prefix_unet):
                target_model = pipe.unet
                model_key = model_key.replace(f"{lora_prefix_unet}_", "")
            elif model_key.startswith(lora_prefix_text_encoder):
                target_model = pipe.text_encoder
                model_key = model_key.replace(f"{lora_prefix_text_encoder}_", "")
            else:
                continue

            # Navigate to the target layer
            parts = model_key.split(".")
            layer = target_model
            try:
                for part in parts:
                    layer = getattr(layer, part)
            except AttributeError:
                logger.debug("Skipping key %s: layer not found", model_key)
                continue

            # Apply LoRA: W' = W + alpha * (up @ down)
            weight_down = lora_state_dict[key].to(device).float()
            weight_up = lora_state_dict[up_key].to(device).float()

            if len(weight_down.shape) == 4:
                # Conv2d weights
                layer.weight.data += alpha * torch.einsum(
                    "i j k l, m j k l -> i m k l",
                    weight_up.unsqueeze(-1).unsqueeze(-1)
                    if weight_up.dim() == 2
                    else weight_up,
                    weight_down.unsqueeze(-1).unsqueeze(-1)
                    if weight_down.dim() == 2
                    else weight_down,
                ).squeeze()
            else:
                layer.weight.data += alpha * torch.mm(weight_up, weight_down)

            visited.append(up_key)

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    pipe.save_pretrained(str(out))
    logger.info("Saved merged pipeline to %s", out)
    return out
