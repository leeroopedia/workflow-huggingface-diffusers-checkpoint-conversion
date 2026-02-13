"""
Validation utilities for verifying checkpoint conversions.

Compares inference outputs between original and converted models
to ensure the conversion preserves model behavior.
"""

import logging
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


def validate_conversion(
    converted_path: str | Path,
    reference_path: Optional[str] = None,
    prompt: str = "a photo of a cat",
    num_inference_steps: int = 2,
    seed: int = 42,
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Validate a converted model by running a quick inference test.

    Loads the converted model, runs a minimal inference pass, and
    optionally compares the output against a reference model.

    Args:
        converted_path: Path to the converted Diffusers model directory.
        reference_path: Optional path or HF ID of a reference model to
            compare against.
        prompt: Text prompt for the inference test.
        num_inference_steps: Number of denoising steps (use low value
            for quick validation).
        seed: Random seed for reproducible generation.
        tolerance: Maximum allowed mean absolute error vs reference.

    Returns:
        Dictionary with validation results:
            - success: Whether the model loads and runs inference
            - output_shape: Shape of the generated output
            - mae: Mean absolute error vs reference (if reference provided)
            - error: Error message (if validation failed)
    """
    from diffusers import DiffusionPipeline

    result: dict[str, Any] = {"success": False}

    try:
        logger.info("Loading converted model from %s", converted_path)
        pipe = DiffusionPipeline.from_pretrained(
            str(converted_path), torch_dtype=torch.float32
        )

        generator = torch.Generator("cpu").manual_seed(seed)
        logger.info("Running inference with prompt: '%s'", prompt)
        output = pipe(
            prompt,
            num_inference_steps=num_inference_steps,
            generator=generator,
            output_type="np",
        )

        images = output.images
        result["success"] = True
        result["output_shape"] = list(images.shape)
        logger.info("Inference succeeded. Output shape: %s", images.shape)

        # Compare with reference if provided
        if reference_path is not None:
            logger.info("Loading reference model from %s", reference_path)
            ref_pipe = DiffusionPipeline.from_pretrained(
                reference_path, torch_dtype=torch.float32
            )
            ref_generator = torch.Generator("cpu").manual_seed(seed)
            ref_output = ref_pipe(
                prompt,
                num_inference_steps=num_inference_steps,
                generator=ref_generator,
                output_type="np",
            )

            import numpy as np

            mae = float(np.mean(np.abs(images - ref_output.images)))
            result["mae"] = mae
            result["within_tolerance"] = mae < tolerance
            logger.info(
                "Reference comparison: MAE=%.6f (tolerance=%.6f, pass=%s)",
                mae,
                tolerance,
                result["within_tolerance"],
            )

    except Exception as e:
        result["error"] = str(e)
        logger.error("Validation failed: %s", e)

    return result


def check_state_dict_completeness(
    model: Any,
    state_dict: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Check if a state dict covers all model parameters.

    Args:
        model: A diffusers model instance.
        state_dict: The converted state dict to check.

    Returns:
        Dictionary with:
            - missing_keys: Keys in the model not in the state dict
            - unexpected_keys: Keys in the state dict not in the model
            - matched_keys: Number of correctly matched keys
            - complete: Whether all keys are matched
    """
    model_keys = set(model.state_dict().keys())
    sd_keys = set(state_dict.keys())

    missing = sorted(model_keys - sd_keys)
    unexpected = sorted(sd_keys - model_keys)
    matched = len(model_keys & sd_keys)

    result = {
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "matched_keys": matched,
        "total_model_keys": len(model_keys),
        "total_state_dict_keys": len(sd_keys),
        "complete": len(missing) == 0 and len(unexpected) == 0,
    }

    if missing:
        logger.warning("Missing %d keys in state dict", len(missing))
    if unexpected:
        logger.warning("Unexpected %d keys in state dict", len(unexpected))

    return result
