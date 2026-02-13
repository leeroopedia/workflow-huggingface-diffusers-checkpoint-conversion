"""
Converter for FLUX.1 checkpoints (Schnell, Dev, and variants).

Handles the explicit key-pop-and-assign mapping pattern used by FLUX models,
including QKV tensor splitting and AdaLayerNorm weight reordering.
"""

import logging
from pathlib import Path
from typing import Optional

import torch

from .base import BaseConverter

logger = logging.getLogger(__name__)


def swap_scale_shift(weight: torch.Tensor) -> torch.Tensor:
    """Swap scale and shift components in AdaLayerNorm weights.

    FLUX uses a different ordering than diffusers for the AdaLayerNorm
    scale/shift parameters.

    Args:
        weight: Original weight tensor of shape (6 * dim,).

    Returns:
        Tensor with scale and shift components reordered.
    """
    shift, scale = weight.chunk(2, dim=0)
    new_weight = torch.cat([scale, shift], dim=0)
    return new_weight


class FluxConverter(BaseConverter):
    """Convert FLUX.1 checkpoints to Diffusers format."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        output_path: str | Path,
        dtype: Optional[torch.dtype] = None,
        num_layers: int = 19,
        num_single_layers: int = 38,
        inner_dim: int = 3072,
        mlp_ratio: float = 4.0,
        convert_transformer: bool = True,
        convert_vae: bool = False,
    ):
        super().__init__(checkpoint_path, output_path, dtype)
        self.num_layers = num_layers
        self.num_single_layers = num_single_layers
        self.inner_dim = inner_dim
        self.mlp_ratio = mlp_ratio
        self.convert_transformer = convert_transformer
        self.convert_vae = convert_vae

    def _convert_transformer_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Map FLUX transformer state dict keys to diffusers format.

        Args:
            state_dict: Original FLUX state dict.

        Returns:
            Converted state dict with diffusers-compatible keys.
        """
        converted = {}

        # Time embedding
        converted["time_text_embed.timestep_embedder.linear_1.weight"] = state_dict.pop(
            "time_in.in_layer.weight"
        )
        converted["time_text_embed.timestep_embedder.linear_1.bias"] = state_dict.pop(
            "time_in.in_layer.bias"
        )
        converted["time_text_embed.timestep_embedder.linear_2.weight"] = state_dict.pop(
            "time_in.out_layer.weight"
        )
        converted["time_text_embed.timestep_embedder.linear_2.bias"] = state_dict.pop(
            "time_in.out_layer.bias"
        )

        # Vector embedding (label)
        converted["time_text_embed.text_embedder.linear_1.weight"] = state_dict.pop(
            "vector_in.in_layer.weight"
        )
        converted["time_text_embed.text_embedder.linear_1.bias"] = state_dict.pop(
            "vector_in.in_layer.bias"
        )
        converted["time_text_embed.text_embedder.linear_2.weight"] = state_dict.pop(
            "vector_in.out_layer.weight"
        )
        converted["time_text_embed.text_embedder.linear_2.bias"] = state_dict.pop(
            "vector_in.out_layer.bias"
        )

        # Guidance embedding (only present in dev model)
        if "guidance_in.in_layer.weight" in state_dict:
            converted["time_text_embed.guidance_embedder.linear_1.weight"] = (
                state_dict.pop("guidance_in.in_layer.weight")
            )
            converted["time_text_embed.guidance_embedder.linear_1.bias"] = (
                state_dict.pop("guidance_in.in_layer.bias")
            )
            converted["time_text_embed.guidance_embedder.linear_2.weight"] = (
                state_dict.pop("guidance_in.out_layer.weight")
            )
            converted["time_text_embed.guidance_embedder.linear_2.bias"] = (
                state_dict.pop("guidance_in.out_layer.bias")
            )

        # Image/text input projections
        converted["context_embedder.weight"] = state_dict.pop("txt_in.weight")
        converted["context_embedder.bias"] = state_dict.pop("txt_in.bias")
        converted["x_embedder.weight"] = state_dict.pop("img_in.weight")
        converted["x_embedder.bias"] = state_dict.pop("img_in.bias")

        # Double transformer blocks
        for i in range(self.num_layers):
            block_prefix = f"double_blocks.{i}"
            out_prefix = f"transformer_blocks.{i}"

            # AdaLayerNorm modulation
            sample_key = f"{block_prefix}.img_mod.lin.weight"
            context_key = f"{block_prefix}.txt_mod.lin.weight"
            if sample_key in state_dict:
                converted[f"{out_prefix}.norm1.linear.weight"] = state_dict.pop(
                    sample_key
                )
                converted[f"{out_prefix}.norm1.linear.bias"] = state_dict.pop(
                    f"{block_prefix}.img_mod.lin.bias"
                )
            if context_key in state_dict:
                converted[f"{out_prefix}.norm1_context.linear.weight"] = state_dict.pop(
                    context_key
                )
                converted[f"{out_prefix}.norm1_context.linear.bias"] = state_dict.pop(
                    f"{block_prefix}.txt_mod.lin.bias"
                )

            # QKV projections (split from combined weight)
            img_qkv = f"{block_prefix}.img_attn.qkv.weight"
            if img_qkv in state_dict:
                qkv = state_dict.pop(img_qkv)
                q, k, v = qkv.chunk(3, dim=0)
                converted[f"{out_prefix}.attn.to_q.weight"] = q
                converted[f"{out_prefix}.attn.to_k.weight"] = k
                converted[f"{out_prefix}.attn.to_v.weight"] = v

                qkv_bias = state_dict.pop(f"{block_prefix}.img_attn.qkv.bias")
                q_bias, k_bias, v_bias = qkv_bias.chunk(3, dim=0)
                converted[f"{out_prefix}.attn.to_q.bias"] = q_bias
                converted[f"{out_prefix}.attn.to_k.bias"] = k_bias
                converted[f"{out_prefix}.attn.to_v.bias"] = v_bias

            txt_qkv = f"{block_prefix}.txt_attn.qkv.weight"
            if txt_qkv in state_dict:
                qkv = state_dict.pop(txt_qkv)
                q, k, v = qkv.chunk(3, dim=0)
                converted[f"{out_prefix}.attn.add_q_proj.weight"] = q
                converted[f"{out_prefix}.attn.add_k_proj.weight"] = k
                converted[f"{out_prefix}.attn.add_v_proj.weight"] = v

                qkv_bias = state_dict.pop(f"{block_prefix}.txt_attn.qkv.bias")
                q_bias, k_bias, v_bias = qkv_bias.chunk(3, dim=0)
                converted[f"{out_prefix}.attn.add_q_proj.bias"] = q_bias
                converted[f"{out_prefix}.attn.add_k_proj.bias"] = k_bias
                converted[f"{out_prefix}.attn.add_v_proj.bias"] = v_bias

            # Output projections
            for src_suffix, dst_suffix in [
                ("img_attn.proj.weight", "attn.to_out.0.weight"),
                ("img_attn.proj.bias", "attn.to_out.0.bias"),
                ("txt_attn.proj.weight", "attn.to_add_out.weight"),
                ("txt_attn.proj.bias", "attn.to_add_out.bias"),
            ]:
                src_key = f"{block_prefix}.{src_suffix}"
                if src_key in state_dict:
                    converted[f"{out_prefix}.{dst_suffix}"] = state_dict.pop(src_key)

            # FF layers
            for src_suffix, dst_suffix in [
                ("img_mlp.0.weight", "ff.net.0.proj.weight"),
                ("img_mlp.0.bias", "ff.net.0.proj.bias"),
                ("img_mlp.2.weight", "ff.net.2.weight"),
                ("img_mlp.2.bias", "ff.net.2.bias"),
                ("txt_mlp.0.weight", "ff_context.net.0.proj.weight"),
                ("txt_mlp.0.bias", "ff_context.net.0.proj.bias"),
                ("txt_mlp.2.weight", "ff_context.net.2.weight"),
                ("txt_mlp.2.bias", "ff_context.net.2.bias"),
            ]:
                src_key = f"{block_prefix}.{src_suffix}"
                if src_key in state_dict:
                    converted[f"{out_prefix}.{dst_suffix}"] = state_dict.pop(src_key)

            # QK norm
            for src_suffix, dst_suffix in [
                ("img_attn.norm.query_norm.scale", "attn.norm_q.weight"),
                ("img_attn.norm.key_norm.scale", "attn.norm_k.weight"),
                ("txt_attn.norm.query_norm.scale", "attn.norm_added_q.weight"),
                ("txt_attn.norm.key_norm.scale", "attn.norm_added_k.weight"),
            ]:
                src_key = f"{block_prefix}.{src_suffix}"
                if src_key in state_dict:
                    converted[f"{out_prefix}.{dst_suffix}"] = state_dict.pop(src_key)

        # Single transformer blocks
        for i in range(self.num_single_layers):
            block_prefix = f"single_blocks.{i}"
            out_prefix = f"single_transformer_blocks.{i}"

            mod_key = f"{block_prefix}.modulation.lin.weight"
            if mod_key in state_dict:
                converted[f"{out_prefix}.norm.linear.weight"] = state_dict.pop(mod_key)
                converted[f"{out_prefix}.norm.linear.bias"] = state_dict.pop(
                    f"{block_prefix}.modulation.lin.bias"
                )

            # Linear1 (combined QKV + MLP input)
            linear1_key = f"{block_prefix}.linear1.weight"
            if linear1_key in state_dict:
                linear1_w = state_dict.pop(linear1_key)
                linear1_b = state_dict.pop(f"{block_prefix}.linear1.bias")
                # Split: Q, K, V each inner_dim, then MLP of inner_dim * mlp_ratio
                split_size = self.inner_dim
                mlp_size = int(self.inner_dim * self.mlp_ratio)
                q, k, v, mlp = linear1_w.split(
                    [split_size, split_size, split_size, mlp_size], dim=0
                )
                q_b, k_b, v_b, mlp_b = linear1_b.split(
                    [split_size, split_size, split_size, mlp_size], dim=0
                )
                converted[f"{out_prefix}.attn.to_q.weight"] = q
                converted[f"{out_prefix}.attn.to_q.bias"] = q_b
                converted[f"{out_prefix}.attn.to_k.weight"] = k
                converted[f"{out_prefix}.attn.to_k.bias"] = k_b
                converted[f"{out_prefix}.attn.to_v.weight"] = v
                converted[f"{out_prefix}.attn.to_v.bias"] = v_b
                converted[f"{out_prefix}.proj_mlp.weight"] = mlp
                converted[f"{out_prefix}.proj_mlp.bias"] = mlp_b

            # Linear2 (output projection)
            linear2_key = f"{block_prefix}.linear2.weight"
            if linear2_key in state_dict:
                converted[f"{out_prefix}.proj_out.weight"] = state_dict.pop(linear2_key)
                converted[f"{out_prefix}.proj_out.bias"] = state_dict.pop(
                    f"{block_prefix}.linear2.bias"
                )

            # QK norm
            for src_suffix, dst_suffix in [
                ("norm.query_norm.scale", "attn.norm_q.weight"),
                ("norm.key_norm.scale", "attn.norm_k.weight"),
            ]:
                src_key = f"{block_prefix}.{src_suffix}"
                if src_key in state_dict:
                    converted[f"{out_prefix}.{dst_suffix}"] = state_dict.pop(src_key)

        # Final layer
        if "final_layer.adaLN_modulation.1.weight" in state_dict:
            converted["norm_out.linear.weight"] = swap_scale_shift(
                state_dict.pop("final_layer.adaLN_modulation.1.weight")
            )
            converted["norm_out.linear.bias"] = swap_scale_shift(
                state_dict.pop("final_layer.adaLN_modulation.1.bias")
            )
        if "final_layer.linear.weight" in state_dict:
            converted["proj_out.weight"] = state_dict.pop("final_layer.linear.weight")
            converted["proj_out.bias"] = state_dict.pop("final_layer.linear.bias")

        if state_dict:
            logger.warning(
                "Unconverted keys remaining: %s", list(state_dict.keys())[:10]
            )

        return converted

    def convert(self) -> Path:
        """Execute the FLUX conversion.

        Returns:
            Path to the output directory.
        """
        from diffusers import FluxTransformer2DModel

        logger.info("Converting FLUX checkpoint: %s", self.checkpoint_path)

        state_dict = self._load_state_dict()
        converted = self._convert_transformer_state_dict(state_dict)
        converted = self._apply_dtype(converted)

        # Detect model configuration
        has_guidance = any("guidance" in k for k in converted)

        config = {
            "num_layers": self.num_layers,
            "num_single_layers": self.num_single_layers,
            "guidance_embeds": has_guidance,
        }

        model = FluxTransformer2DModel(**config)
        model.load_state_dict(converted, strict=True)

        if self.dtype is not None:
            model = model.to(self.dtype)

        return self._save_model(model)


def convert_flux(
    checkpoint_path: str,
    output_path: str,
    dtype: Optional[str] = None,
    num_layers: int = 19,
    num_single_layers: int = 38,
) -> Path:
    """Functional interface for FLUX conversion.

    Args:
        checkpoint_path: Path to the FLUX checkpoint file.
        output_path: Directory for the converted model.
        dtype: Target dtype string ("fp16", "bf16", "fp32", or None).
        num_layers: Number of double transformer layers.
        num_single_layers: Number of single transformer layers.

    Returns:
        Path to the output directory.
    """
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map.get(dtype) if dtype else None

    converter = FluxConverter(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        dtype=torch_dtype,
        num_layers=num_layers,
        num_single_layers=num_single_layers,
    )
    return converter.convert()
