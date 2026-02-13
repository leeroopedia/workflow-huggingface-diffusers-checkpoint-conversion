"""
I/O helper utilities for checkpoint downloading and model saving.

Handles downloading checkpoints from Hugging Face Hub and saving
converted models in the standard Diffusers directory format.
"""

import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


def download_checkpoint(
    repo_id: str,
    filename: str,
    local_dir: Optional[str] = None,
    token: Optional[str] = None,
) -> Path:
    """Download a checkpoint file from Hugging Face Hub.

    Args:
        repo_id: Hugging Face repository ID (e.g. "black-forest-labs/FLUX.1-schnell").
        filename: Name of the file to download.
        local_dir: Local directory for the download. If None, uses the
            HF cache directory.
        token: Hugging Face authentication token.

    Returns:
        Path to the downloaded file.
    """
    from huggingface_hub import hf_hub_download

    logger.info("Downloading %s from %s", filename, repo_id)

    kwargs: dict[str, Any] = {"repo_id": repo_id, "filename": filename}
    if local_dir is not None:
        kwargs["local_dir"] = local_dir
    if token is not None:
        kwargs["token"] = token

    path = hf_hub_download(**kwargs)
    logger.info("Downloaded to %s", path)
    return Path(path)


def save_converted_model(
    model_or_pipeline: Any,
    output_path: str | Path,
    safe_serialization: bool = True,
    max_shard_size: str = "5GB",
) -> Path:
    """Save a converted model or pipeline in Diffusers format.

    Args:
        model_or_pipeline: A diffusers model or pipeline instance with
            a `save_pretrained` method.
        output_path: Directory to save the converted model.
        safe_serialization: Use safetensors format (recommended).
        max_shard_size: Maximum shard size for weight files.

    Returns:
        Path to the output directory.
    """
    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Saving converted model to %s (safetensors=%s, max_shard=%s)",
        out,
        safe_serialization,
        max_shard_size,
    )

    model_or_pipeline.save_pretrained(
        str(out),
        safe_serialization=safe_serialization,
        max_shard_size=max_shard_size,
    )

    logger.info("Model saved successfully to %s", out)
    return out


def push_to_hub(
    model_or_pipeline: Any,
    repo_id: str,
    commit_message: str = "Upload converted model",
    private: bool = False,
    token: Optional[str] = None,
) -> str:
    """Push a converted model to Hugging Face Hub.

    Args:
        model_or_pipeline: Model or pipeline to upload.
        repo_id: Target Hugging Face repository ID.
        commit_message: Commit message for the upload.
        private: Whether the repo should be private.
        token: Hugging Face authentication token.

    Returns:
        URL of the uploaded repository.
    """
    logger.info("Pushing to Hugging Face Hub: %s", repo_id)

    model_or_pipeline.push_to_hub(
        repo_id,
        commit_message=commit_message,
        private=private,
        token=token,
        safe_serialization=True,
    )

    url = f"https://huggingface.co/{repo_id}"
    logger.info("Pushed to %s", url)
    return url
