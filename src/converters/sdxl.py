"""
Converter for Stable Diffusion XL (Base and Refiner) checkpoints.

Delegates to the diffusers built-in SDXL conversion utilities.
"""

import logging
from pathlib import Path
from typing import Optional

import torch

from .base import BaseConverter

logger = logging.getLogger(__name__)


class SDXLConverter(BaseConverter):
    """Convert Stable Diffusion XL checkpoints to Diffusers format."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        output_path: str | Path,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__(checkpoint_path, output_path, dtype)

    def convert(self) -> Path:
        """Execute the SDXL conversion using from_single_file.

        Returns:
            Path to the output directory.
        """
        from diffusers import StableDiffusionXLPipeline

        logger.info("Converting SDXL checkpoint: %s", self.checkpoint_path)

        pipe = StableDiffusionXLPipeline.from_single_file(
            str(self.checkpoint_path),
            torch_dtype=self.dtype or torch.float32,
        )

        self.output_path.mkdir(parents=True, exist_ok=True)
        pipe.save_pretrained(str(self.output_path))
        logger.info("Saved converted SDXL pipeline to %s", self.output_path)
        return self.output_path


def convert_sdxl(
    checkpoint_path: str,
    output_path: str,
    dtype: Optional[str] = None,
) -> Path:
    """Functional interface for SDXL conversion.

    Args:
        checkpoint_path: Path to the SDXL checkpoint file.
        output_path: Directory for the converted model.
        dtype: Target dtype string ("fp16", "bf16", "fp32", or None).

    Returns:
        Path to the output directory.
    """
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map.get(dtype) if dtype else None

    converter = SDXLConverter(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        dtype=torch_dtype,
    )
    return converter.convert()
