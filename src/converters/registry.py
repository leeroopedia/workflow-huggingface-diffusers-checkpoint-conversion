"""
Converter registry that maps model types to their conversion functions.

Each converter wraps the appropriate diffusers conversion script,
providing a uniform interface for the CLI and programmatic usage.
"""

import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Registry: model_type -> converter callable
CONVERTER_REGISTRY: dict[str, dict] = {
    "stable_diffusion_v1": {
        "description": "Stable Diffusion v1.x (SD 1.4, 1.5, etc.)",
        "module": "src.converters.stable_diffusion",
        "function": "convert_stable_diffusion",
        "diffusers_script": "convert_original_stable_diffusion_to_diffusers.py",
    },
    "stable_diffusion_v2": {
        "description": "Stable Diffusion v2.x (SD 2.0, 2.1)",
        "module": "src.converters.stable_diffusion",
        "function": "convert_stable_diffusion",
        "diffusers_script": "convert_original_stable_diffusion_to_diffusers.py",
    },
    "stable_diffusion_xl_base": {
        "description": "Stable Diffusion XL Base",
        "module": "src.converters.sdxl",
        "function": "convert_sdxl",
        "diffusers_script": "convert_stable_diffusion_xl_to_diffusers.py",
    },
    "stable_diffusion_xl_refiner": {
        "description": "Stable Diffusion XL Refiner",
        "module": "src.converters.sdxl",
        "function": "convert_sdxl",
        "diffusers_script": "convert_stable_diffusion_xl_to_diffusers.py",
    },
    "flux": {
        "description": "FLUX.1 (Schnell, Dev, variants)",
        "module": "src.converters.flux",
        "function": "convert_flux",
        "diffusers_script": "convert_flux_to_diffusers.py",
    },
    "sd3": {
        "description": "Stable Diffusion 3 / 3.5",
        "module": "src.converters.sd3",
        "function": "convert_sd3",
        "diffusers_script": "convert_sd3_to_diffusers.py",
    },
    "wan": {
        "description": "Wan (T2V, I2V, VACE, Animate)",
        "module": "src.converters.wan",
        "function": "convert_wan",
        "diffusers_script": "convert_wan_to_diffusers.py",
    },
    "hunyuan_video": {
        "description": "HunyuanVideo",
        "module": "src.converters.hunyuan_video",
        "function": "convert_hunyuan_video",
        "diffusers_script": "convert_hunyuan_video_to_diffusers.py",
    },
    "cogvideox": {
        "description": "CogVideoX",
        "module": "src.converters.cogvideox",
        "function": "convert_cogvideox",
        "diffusers_script": "convert_cogvideox_to_diffusers.py",
    },
    "aura_flow": {
        "description": "AuraFlow",
        "module": "src.converters.aura_flow",
        "function": "convert_aura_flow",
        "diffusers_script": "convert_aura_flow_to_diffusers.py",
    },
    "ltx_video": {
        "description": "LTX Video",
        "module": "src.converters.ltx_video",
        "function": "convert_ltx_video",
        "diffusers_script": "convert_ltx_to_diffusers.py",
    },
}

# Reverse conversion registry
REVERSE_CONVERTER_REGISTRY: dict[str, dict] = {
    "stable_diffusion_v1": {
        "description": "Diffusers -> Original SD format",
        "diffusers_script": "convert_diffusers_to_original_stable_diffusion.py",
    },
    "stable_diffusion_xl_base": {
        "description": "Diffusers -> Original SDXL format",
        "diffusers_script": "convert_diffusers_to_original_sdxl.py",
    },
}


def get_converter(model_type: str) -> Optional[dict]:
    """Look up the converter entry for a given model type.

    Args:
        model_type: Architecture identifier (e.g. "flux", "sd3", "wan").

    Returns:
        Registry entry dict with keys: description, module, function,
        diffusers_script. Returns None if no converter is registered.
    """
    entry = CONVERTER_REGISTRY.get(model_type)
    if entry is None:
        logger.warning(
            "No converter registered for model type '%s'. "
            "Available types: %s",
            model_type,
            ", ".join(sorted(CONVERTER_REGISTRY.keys())),
        )
    return entry


def list_converters() -> list[dict[str, str]]:
    """List all available converters with their descriptions.

    Returns:
        List of dicts with keys: model_type, description, diffusers_script.
    """
    return [
        {
            "model_type": model_type,
            "description": entry["description"],
            "diffusers_script": entry["diffusers_script"],
        }
        for model_type, entry in sorted(CONVERTER_REGISTRY.items())
    ]
