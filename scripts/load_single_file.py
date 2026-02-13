#!/usr/bin/env python3
"""
Load a checkpoint directly using from_single_file (no full conversion needed).

This provides a quick way to use monolithic checkpoint files with the
Diffusers library without running a separate conversion step. The model
configuration is inferred from the checkpoint structure.

Usage:
    # Load and save as Diffusers format
    python scripts/load_single_file.py --checkpoint_path model.safetensors --output_path ./model

    # Load with specific pipeline class
    python scripts/load_single_file.py \\
        --checkpoint_path model.safetensors \\
        --pipeline_class StableDiffusionXLPipeline \\
        --output_path ./model

    # Load a specific component (e.g., VAE only)
    python scripts/load_single_file.py \\
        --checkpoint_path vae.safetensors \\
        --model_class AutoencoderKL \\
        --output_path ./vae
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path or URL to the checkpoint file (.safetensors, .ckpt)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Directory where the loaded model will be saved",
    )
    parser.add_argument(
        "--pipeline_class",
        type=str,
        default=None,
        help=(
            "Pipeline class to use (e.g. StableDiffusionPipeline, "
            "StableDiffusionXLPipeline). If not set, uses DiffusionPipeline."
        ),
    )
    parser.add_argument(
        "--model_class",
        type=str,
        default=None,
        help=(
            "Model class for loading a single component "
            "(e.g. AutoencoderKL, UNet2DConditionModel). "
            "Mutually exclusive with --pipeline_class."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["fp16", "bf16", "fp32"],
        default=None,
        help="Target dtype for the loaded model",
    )
    parser.add_argument(
        "--original_config",
        type=str,
        default=None,
        help="Path to the original YAML config file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for loading (cpu or cuda)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map.get(args.dtype) if args.dtype else None

    if args.model_class and args.pipeline_class:
        logger.error("--model_class and --pipeline_class are mutually exclusive")
        sys.exit(1)

    if args.model_class:
        from src.loaders.single_file_loader import load_model_from_single_file

        model = load_model_from_single_file(
            checkpoint_path=args.checkpoint_path,
            model_class=args.model_class,
            torch_dtype=torch_dtype,
            config=args.original_config,
        )
    else:
        from src.loaders.single_file_loader import load_pipeline_from_single_file

        model = load_pipeline_from_single_file(
            checkpoint_path=args.checkpoint_path,
            pipeline_class=args.pipeline_class,
            torch_dtype=torch_dtype,
            original_config=args.original_config,
            device=args.device,
        )

    # Save to output path
    from src.utils.io_helpers import save_converted_model

    save_converted_model(model, args.output_path)
    logger.info("Saved to %s", args.output_path)


if __name__ == "__main__":
    main()
