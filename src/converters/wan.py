"""
Converter for Wan video model checkpoints (T2V, I2V, VACE, Animate).

Uses dictionary-based string replacement for key remapping, which
is the primary pattern for Wan models in the Diffusers codebase.
"""

import logging
from pathlib import Path
from typing import Optional

import torch

from .base import BaseConverter

logger = logging.getLogger(__name__)

# Key rename mapping for Wan transformer weights
TRANSFORMER_KEYS_RENAME_DICT: dict[str, str] = {
    "model.diffusion_model.": "",
    "head.": "proj_out.",
    "modulation": "scale_shift_table",
    "blocks.": "transformer_blocks.",
    "cross_attn.q_linear": "attn2.to_q",
    "cross_attn.kv_linear": "attn2.to_kv",
    "cross_attn.o_linear": "attn2.to_out.0",
    "cross_attn.norm_q": "attn2.norm_q",
    "cross_attn.norm_k": "attn2.norm_k",
    "self_attn.q_linear": "attn1.to_q",
    "self_attn.kv_linear": "attn1.to_kv",
    "self_attn.o_linear": "attn1.to_out.0",
    "self_attn.norm_q": "attn1.norm_q",
    "self_attn.norm_k": "attn1.norm_k",
    "ffn.0": "ff.net.0",
    "ffn.2": "ff.net.2",
    "text_embedding": "condition_embedder.text_embedder",
    "time_embedding.0": "condition_embedder.time_embedder.linear_1",
    "time_embedding.2": "condition_embedder.time_embedder.linear_2",
    "time_projection.1": "condition_embedder.time_proj",
    "patch_embedding.proj": "patch_embed.proj",
    "patch_embedding.text_proj": "condition_embedder.text_proj",
}


class WanConverter(BaseConverter):
    """Convert Wan video model checkpoints to Diffusers format."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        output_path: str | Path,
        dtype: Optional[torch.dtype] = None,
        model_type: str = "Wan-T2V",
    ):
        super().__init__(checkpoint_path, output_path, dtype)
        self.model_type = model_type

    def _convert_transformer_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Apply Wan key renaming to the transformer state dict.

        Args:
            state_dict: Original Wan state dict.

        Returns:
            Converted state dict with diffusers-compatible keys.
        """
        return self._apply_key_mapping(state_dict, TRANSFORMER_KEYS_RENAME_DICT)

    def convert(self) -> Path:
        """Execute the Wan conversion.

        Returns:
            Path to the output directory.
        """
        from diffusers import WanTransformer3DModel

        logger.info(
            "Converting Wan checkpoint (%s): %s",
            self.model_type,
            self.checkpoint_path,
        )

        state_dict = self._load_state_dict()
        converted = self._convert_transformer_state_dict(state_dict)
        converted = self._apply_dtype(converted)

        model = WanTransformer3DModel()
        model.load_state_dict(converted, strict=False)

        if self.dtype is not None:
            model = model.to(self.dtype)

        return self._save_model(model)


def convert_wan(
    checkpoint_path: str,
    output_path: str,
    dtype: Optional[str] = None,
    model_type: str = "Wan-T2V",
) -> Path:
    """Functional interface for Wan conversion.

    Args:
        checkpoint_path: Path to the Wan checkpoint file.
        output_path: Directory for the converted model.
        dtype: Target dtype string ("fp16", "bf16", "fp32", or None).
        model_type: Wan model variant (Wan-T2V, Wan-I2V, etc.).

    Returns:
        Path to the output directory.
    """
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map.get(dtype) if dtype else None

    converter = WanConverter(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        dtype=torch_dtype,
        model_type=model_type,
    )
    return converter.convert()
