"""
Base converter class providing shared functionality for all architecture converters.

Each model-specific converter subclasses BaseConverter and implements
the `convert()` method with the appropriate weight mapping logic.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


class BaseConverter(ABC):
    """Abstract base class for checkpoint converters.

    Subclasses must implement `convert()` to perform the actual weight
    mapping and model assembly for their target architecture.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        output_path: str | Path,
        dtype: Optional[torch.dtype] = None,
    ):
        """Initialize the converter.

        Args:
            checkpoint_path: Path to the source checkpoint file.
            output_path: Directory where converted model will be saved.
            dtype: Target dtype for the converted weights. If None,
                preserves the original dtype.
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.output_path = Path(output_path)
        self.dtype = dtype

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

    @abstractmethod
    def convert(self) -> Path:
        """Execute the conversion and save the result.

        Returns:
            Path to the output directory containing the converted model.

        Raises:
            RuntimeError: If the conversion fails.
        """
        ...

    def _load_state_dict(self) -> dict[str, torch.Tensor]:
        """Load the source checkpoint state dict."""
        from src.detection.identifier import load_state_dict

        return load_state_dict(self.checkpoint_path)

    def _apply_key_mapping(
        self,
        state_dict: dict[str, torch.Tensor],
        key_mapping: dict[str, str],
    ) -> dict[str, torch.Tensor]:
        """Apply a dictionary-based key rename to a state dict.

        Args:
            state_dict: Original state dict.
            key_mapping: Mapping of old_key_substring -> new_key_substring.

        Returns:
            New state dict with renamed keys.
        """
        converted = {}
        for key, value in state_dict.items():
            new_key = key
            for old_substr, new_substr in key_mapping.items():
                new_key = new_key.replace(old_substr, new_substr)
            converted[new_key] = value
        return converted

    def _apply_dtype(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Cast all tensors in the state dict to the target dtype."""
        if self.dtype is None:
            return state_dict
        return {k: v.to(self.dtype) for k, v in state_dict.items()}

    def _save_model(self, model: Any, subfolder: Optional[str] = None) -> Path:
        """Save a diffusers model to the output directory.

        Args:
            model: A diffusers model with a `save_pretrained` method.
            subfolder: Optional subdirectory within output_path.

        Returns:
            Path where the model was saved.
        """
        save_dir = self.output_path
        if subfolder:
            save_dir = save_dir / subfolder
        save_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Saving converted model to %s", save_dir)
        model.save_pretrained(str(save_dir))
        return save_dir
