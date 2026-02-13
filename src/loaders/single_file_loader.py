"""
Single-file loading utilities for on-the-fly checkpoint conversion.

Provides a simplified interface around diffusers' `from_single_file` method,
enabling direct loading of monolithic .ckpt/.safetensors files as diffusers
pipelines or models without a separate conversion step.
"""

import logging
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


def load_pipeline_from_single_file(
    checkpoint_path: str,
    pipeline_class: Optional[str] = None,
    torch_dtype: Optional[torch.dtype] = None,
    original_config: Optional[str] = None,
    device: str = "cpu",
    **kwargs: Any,
) -> Any:
    """Load a diffusers pipeline from a single checkpoint file.

    This wraps `from_single_file` to auto-detect the pipeline type
    and load the checkpoint without a prior conversion step.

    Args:
        checkpoint_path: Path or URL to the checkpoint file.
        pipeline_class: Explicit pipeline class name (e.g.
            "StableDiffusionPipeline"). If None, auto-detected.
        torch_dtype: Target dtype (e.g. torch.float16).
        original_config: Path to the original YAML config file.
        device: Target device for the loaded pipeline.
        **kwargs: Additional arguments passed to from_single_file.

    Returns:
        Loaded diffusers pipeline instance.

    Raises:
        ValueError: If the pipeline class cannot be determined.
    """
    import diffusers

    if pipeline_class is not None:
        cls = getattr(diffusers, pipeline_class, None)
        if cls is None:
            raise ValueError(
                f"Unknown pipeline class '{pipeline_class}'. "
                "Must be a class name from the diffusers library."
            )
    else:
        cls = diffusers.DiffusionPipeline

    logger.info(
        "Loading pipeline from single file: %s (class=%s, dtype=%s)",
        checkpoint_path,
        cls.__name__,
        torch_dtype,
    )

    load_kwargs: dict[str, Any] = {}
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    if original_config is not None:
        load_kwargs["original_config"] = original_config
    load_kwargs.update(kwargs)

    pipe = cls.from_single_file(checkpoint_path, **load_kwargs)

    if device != "cpu":
        pipe = pipe.to(device)

    logger.info("Pipeline loaded successfully: %s", type(pipe).__name__)
    return pipe


def load_model_from_single_file(
    checkpoint_path: str,
    model_class: str,
    torch_dtype: Optional[torch.dtype] = None,
    config: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Load a single diffusers model component from a checkpoint file.

    Args:
        checkpoint_path: Path or URL to the checkpoint file.
        model_class: Model class name (e.g. "AutoencoderKL",
            "UNet2DConditionModel").
        torch_dtype: Target dtype.
        config: HF repo ID or local path for the model config.
        **kwargs: Additional arguments passed to from_single_file.

    Returns:
        Loaded diffusers model instance.

    Raises:
        ValueError: If the model class is not found.
    """
    import diffusers

    cls = getattr(diffusers, model_class, None)
    if cls is None:
        raise ValueError(
            f"Unknown model class '{model_class}'. "
            "Must be a class name from the diffusers library."
        )

    logger.info(
        "Loading model from single file: %s (class=%s)", checkpoint_path, model_class
    )

    load_kwargs: dict[str, Any] = {}
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    if config is not None:
        load_kwargs["config"] = config
    load_kwargs.update(kwargs)

    model = cls.from_single_file(checkpoint_path, **load_kwargs)
    logger.info("Model loaded: %s", type(model).__name__)
    return model
