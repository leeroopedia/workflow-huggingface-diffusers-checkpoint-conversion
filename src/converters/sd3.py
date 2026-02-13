"""
Converter for Stable Diffusion 3 / 3.5 checkpoints.

Handles SD3 transformer conversion with automatic configuration detection
based on checkpoint tensor shapes and key patterns.
"""

import logging
from pathlib import Path
from typing import Optional

import torch

from .base import BaseConverter

logger = logging.getLogger(__name__)


def swap_scale_shift(weight: torch.Tensor, dim: int) -> torch.Tensor:
    """Swap scale and shift in AdaLayerNorm weights for SD3.

    Args:
        weight: AdaLayerNorm parameter tensor.
        dim: Dimension of the model's hidden state.

    Returns:
        Tensor with reordered scale/shift components.
    """
    shift, scale = weight.chunk(2, dim=0)
    new_weight = torch.cat([scale, shift], dim=0)
    return new_weight


class SD3Converter(BaseConverter):
    """Convert Stable Diffusion 3 checkpoints to Diffusers format."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        output_path: str | Path,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__(checkpoint_path, output_path, dtype)

    def _detect_config(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict:
        """Infer SD3 model configuration from checkpoint structure.

        Args:
            state_dict: The loaded checkpoint state dict.

        Returns:
            Configuration dict for SD3Transformer2DModel.
        """
        # Count number of joint blocks
        num_layers = 0
        for key in state_dict:
            if "joint_blocks" in key:
                block_idx = int(key.split("joint_blocks.")[1].split(".")[0])
                num_layers = max(num_layers, block_idx + 1)

        # Detect qk_norm
        has_qk_norm = any("ln_q" in k for k in state_dict)

        # Detect caption projection dimension
        caption_projection_dim = None
        for key in state_dict:
            if "context_embedder" in key and "weight" in key:
                caption_projection_dim = state_dict[key].shape[0]
                break

        logger.info(
            "Detected SD3 config: %d layers, qk_norm=%s, caption_dim=%s",
            num_layers,
            has_qk_norm,
            caption_projection_dim,
        )

        return {
            "num_layers": num_layers,
            "qk_norm": "rms_norm" if has_qk_norm else None,
            "caption_projection_dim": caption_projection_dim,
        }

    def convert(self) -> Path:
        """Execute the SD3 conversion.

        Returns:
            Path to the output directory.
        """
        from diffusers import SD3Transformer2DModel

        logger.info("Converting SD3 checkpoint: %s", self.checkpoint_path)

        state_dict = self._load_state_dict()

        # Strip common prefixes
        cleaned = {}
        for key, value in state_dict.items():
            new_key = key.replace("model.diffusion_model.", "")
            cleaned[new_key] = value
        state_dict = cleaned

        config = self._detect_config(state_dict)
        model = SD3Transformer2DModel(**config)

        if self.dtype is not None:
            state_dict = self._apply_dtype(state_dict)

        model.load_state_dict(state_dict, strict=False)

        if self.dtype is not None:
            model = model.to(self.dtype)

        return self._save_model(model)


def convert_sd3(
    checkpoint_path: str,
    output_path: str,
    dtype: Optional[str] = None,
) -> Path:
    """Functional interface for SD3 conversion.

    Args:
        checkpoint_path: Path to the SD3 checkpoint file.
        output_path: Directory for the converted model.
        dtype: Target dtype string ("fp16", "bf16", "fp32", or None).

    Returns:
        Path to the output directory.
    """
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map.get(dtype) if dtype else None

    converter = SD3Converter(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        dtype=torch_dtype,
    )
    return converter.convert()
