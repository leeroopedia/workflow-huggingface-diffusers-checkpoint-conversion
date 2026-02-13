"""
Converter for Stable Diffusion v1.x and v2.x checkpoints.

Wraps the diffusers `convert_original_stable_diffusion_to_diffusers` logic
to convert monolithic .ckpt/.safetensors files into the multi-directory
Diffusers format.
"""

import logging
from pathlib import Path
from typing import Optional

import torch
from diffusers import StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion.convert_from_ckpt import (
    download_from_original_stable_diffusion_ckpt,
)

from .base import BaseConverter

logger = logging.getLogger(__name__)

# Map of scheduler type names to their diffusers class names
SCHEDULER_MAP = {
    "pndm": "PNDMScheduler",
    "lms": "LMSDiscreteScheduler",
    "ddim": "DDIMScheduler",
    "euler": "EulerDiscreteScheduler",
    "euler-ancestral": "EulerAncestralDiscreteScheduler",
    "dpm": "DPMSolverMultistepScheduler",
}


class StableDiffusionConverter(BaseConverter):
    """Convert Stable Diffusion v1/v2 checkpoints to Diffusers format."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        output_path: str | Path,
        dtype: Optional[torch.dtype] = None,
        original_config_file: Optional[str] = None,
        scheduler_type: str = "pndm",
        prediction_type: Optional[str] = None,
        image_size: int = 512,
        extract_ema: bool = False,
        upcast_attention: bool = False,
    ):
        super().__init__(checkpoint_path, output_path, dtype)
        self.original_config_file = original_config_file
        self.scheduler_type = scheduler_type
        self.prediction_type = prediction_type
        self.image_size = image_size
        self.extract_ema = extract_ema
        self.upcast_attention = upcast_attention

    def convert(self) -> Path:
        """Execute the conversion using diffusers' built-in converter.

        Returns:
            Path to the output directory.
        """
        logger.info(
            "Converting Stable Diffusion checkpoint: %s", self.checkpoint_path
        )

        pipe = download_from_original_stable_diffusion_ckpt(
            checkpoint_path_or_dict=str(self.checkpoint_path),
            original_config_file=self.original_config_file,
            image_size=self.image_size,
            prediction_type=self.prediction_type,
            extract_ema=self.extract_ema,
            scheduler_type=self.scheduler_type,
            upcast_attention=self.upcast_attention,
        )

        if self.dtype is not None:
            pipe = pipe.to(self.dtype)

        self.output_path.mkdir(parents=True, exist_ok=True)
        pipe.save_pretrained(str(self.output_path))
        logger.info("Saved converted pipeline to %s", self.output_path)
        return self.output_path


def convert_stable_diffusion(
    checkpoint_path: str,
    output_path: str,
    dtype: Optional[str] = None,
    scheduler_type: str = "pndm",
    prediction_type: Optional[str] = None,
    image_size: int = 512,
    extract_ema: bool = False,
    upcast_attention: bool = False,
    original_config_file: Optional[str] = None,
) -> Path:
    """Functional interface for Stable Diffusion conversion.

    Args:
        checkpoint_path: Path to the .ckpt or .safetensors file.
        output_path: Directory for the converted model.
        dtype: Target dtype string ("fp16", "bf16", "fp32", or None).
        scheduler_type: Scheduler to use (pndm, lms, ddim, euler, etc.).
        prediction_type: "epsilon" or "v_prediction".
        image_size: Model's target image size (512 or 768).
        extract_ema: Whether to extract EMA weights.
        upcast_attention: Whether to upcast attention (for SD 2.1).
        original_config_file: Path to the original YAML config.

    Returns:
        Path to the output directory.
    """
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map.get(dtype) if dtype else None

    converter = StableDiffusionConverter(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        dtype=torch_dtype,
        original_config_file=original_config_file,
        scheduler_type=scheduler_type,
        prediction_type=prediction_type,
        image_size=image_size,
        extract_ema=extract_ema,
        upcast_attention=upcast_attention,
    )
    return converter.convert()
