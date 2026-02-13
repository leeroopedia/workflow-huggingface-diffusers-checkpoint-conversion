"""
Checkpoint format identification and model type inference.

Analyzes the structure and key naming patterns of checkpoint state dicts
to determine the original model architecture and appropriate conversion path.

This module mirrors the logic in diffusers' `infer_diffusers_model_type` but
exposes it through a cleaner interface for use in automated conversion pipelines.
"""

import logging
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# Signature keys used to detect specific model architectures.
# Each entry maps a model type string to one or more checkpoint keys
# whose presence (or absence) identifies that architecture.
CHECKPOINT_KEY_NAMES: dict[str, list[str]] = {
    "stable_diffusion_v1": [
        "model.diffusion_model.output_blocks.11.0.skip_connection.weight",
    ],
    "stable_diffusion_v2": [
        "model.diffusion_model.output_blocks.11.0.skip_connection.weight",
    ],
    "stable_diffusion_xl_base": [
        "conditioner.embedders.1.model.transformer.resblocks.9.mlp.c_proj.bias",
    ],
    "stable_diffusion_xl_refiner": [
        "conditioner.embedders.0.model.transformer.resblocks.9.mlp.c_proj.bias",
    ],
    "sd3": [
        "model.diffusion_model.joint_blocks.0.x_block.attn.ln_q.weight",
        "joint_blocks.0.x_block.attn.ln_q.weight",
    ],
    "flux": [
        "double_blocks.0.img_attn.proj.weight",
        "model.diffusion_model.double_blocks.0.img_attn.proj.weight",
    ],
    "wan": [
        "model.diffusion_model.head.modulation",
        "head.modulation",
    ],
    "hunyuan_video": [
        "txt_blocks.0.cross_attn.k_proj.weight",
    ],
    "cogvideox": [
        "transformer_blocks.0.norm1.linear.weight",
    ],
    "aura_flow": [
        "cond_seq_linear.weight",
    ],
    "ltx_video": [
        "transformer_blocks.0.scale_shift_table",
    ],
}


def load_state_dict(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    """Load a state dict from a checkpoint file.

    Supports .safetensors and .ckpt/.pt/.pth/.bin formats.

    Args:
        checkpoint_path: Path to the checkpoint file.

    Returns:
        State dict mapping key names to tensors.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        ValueError: If the file format is not supported.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    suffix = path.suffix.lower()
    logger.info("Loading checkpoint from %s (format: %s)", path.name, suffix)

    if suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    elif suffix in (".ckpt", ".pt", ".pth", ".bin"):
        data = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(data, dict) and "state_dict" in data:
            return data["state_dict"]
        return data
    else:
        raise ValueError(
            f"Unsupported checkpoint format '{suffix}'. "
            "Expected .safetensors, .ckpt, .pt, .pth, or .bin"
        )


def _check_keys_present(
    state_dict: dict[str, torch.Tensor], keys: list[str]
) -> bool:
    """Return True if any of the given keys exist in the state dict."""
    return any(k in state_dict for k in keys)


def _disambiguate_sd_version(
    state_dict: dict[str, torch.Tensor],
) -> str:
    """Distinguish between SD v1 and SD v2 based on cross-attention dimensions."""
    # SD v2 uses a 1024-dim cross attention embedding
    key = "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight"
    if key in state_dict:
        if state_dict[key].shape[1] == 1024:
            return "stable_diffusion_v2"
    return "stable_diffusion_v1"


def _detect_inpainting(state_dict: dict[str, torch.Tensor]) -> bool:
    """Check if checkpoint is an inpainting model (9-channel input)."""
    for key in state_dict:
        if "input_blocks.0.0.weight" in key or "conv_in.weight" in key:
            if state_dict[key].shape[1] == 9:
                return True
    return False


def identify_checkpoint_format(
    checkpoint_path: str | Path,
    state_dict: Optional[dict[str, torch.Tensor]] = None,
) -> dict[str, str | bool]:
    """Identify the format and architecture of a checkpoint file.

    Examines the checkpoint's state dict keys and tensor shapes to determine
    the model architecture and variant.

    Args:
        checkpoint_path: Path to the checkpoint file.
        state_dict: Pre-loaded state dict. If None, will be loaded from
            checkpoint_path.

    Returns:
        Dictionary with detection results:
            - model_type: Architecture identifier string
            - is_inpainting: Whether this is an inpainting variant
            - file_format: File extension (.safetensors, .ckpt, etc.)
            - num_keys: Number of keys in the state dict

    Raises:
        ValueError: If the model type cannot be determined.
    """
    path = Path(checkpoint_path)
    if state_dict is None:
        state_dict = load_state_dict(path)

    result: dict[str, str | bool | int] = {
        "file_format": path.suffix.lower(),
        "num_keys": len(state_dict),
        "is_inpainting": _detect_inpainting(state_dict),
    }

    # Check architectures in priority order (most specific first)
    priority_order = [
        "flux",
        "sd3",
        "wan",
        "hunyuan_video",
        "cogvideox",
        "aura_flow",
        "ltx_video",
        "stable_diffusion_xl_base",
        "stable_diffusion_xl_refiner",
        "stable_diffusion_v1",
    ]

    for model_type in priority_order:
        signature_keys = CHECKPOINT_KEY_NAMES.get(model_type, [])
        if _check_keys_present(state_dict, signature_keys):
            # SD v1/v2 need further disambiguation
            if model_type == "stable_diffusion_v1":
                model_type = _disambiguate_sd_version(state_dict)
            result["model_type"] = model_type
            logger.info(
                "Detected model type: %s (%d keys, inpainting=%s)",
                model_type,
                result["num_keys"],
                result["is_inpainting"],
            )
            return result

    raise ValueError(
        f"Unable to identify model type from checkpoint at {path}. "
        f"The checkpoint has {len(state_dict)} keys but none matched "
        "known architecture signatures. Supported types: "
        + ", ".join(priority_order)
    )
