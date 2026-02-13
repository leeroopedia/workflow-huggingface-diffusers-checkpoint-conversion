#!/usr/bin/env python3
"""
Merge LoRA weights into a base Stable Diffusion model.

Takes a base diffusers model and a LoRA safetensors file, applies the
LoRA delta weights, and saves the merged result as a standard pipeline.

Usage:
    python scripts/merge_lora.py \\
        --base_model_path stable-diffusion-v1-5/stable-diffusion-v1-5 \\
        --lora_path lora_weights.safetensors \\
        --output_path ./merged_model

    python scripts/merge_lora.py \\
        --base_model_path ./my_model \\
        --lora_path lora.safetensors \\
        --output_path ./merged \\
        --alpha 0.5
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
        "--base_model_path",
        type=str,
        required=True,
        help="Path or HF model ID for the base pipeline",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        required=True,
        help="Path to the LoRA safetensors file",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Directory for the merged pipeline",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.75,
        help="LoRA merge ratio (0.0=no effect, 1.0=full, default: 0.75)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for computation (cpu or cuda)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from src.converters.lora import merge_lora_into_pipeline

    result = merge_lora_into_pipeline(
        base_model_path=args.base_model_path,
        lora_path=args.lora_path,
        output_path=args.output_path,
        alpha=args.alpha,
        device=args.device,
    )

    logger.info("LoRA merge complete. Output: %s", result)


if __name__ == "__main__":
    main()
