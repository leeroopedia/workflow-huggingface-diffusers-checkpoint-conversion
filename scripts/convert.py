#!/usr/bin/env python3
"""
Convert a model checkpoint to Diffusers format.

This is the main entry point for checkpoint conversion. It auto-detects
the model architecture from the checkpoint and runs the appropriate
conversion pipeline.

Usage:
    # Auto-detect and convert
    python scripts/convert.py --checkpoint_path model.safetensors --output_path ./converted

    # Specify model type explicitly
    python scripts/convert.py --checkpoint_path model.safetensors --output_path ./converted --model_type flux

    # Convert with specific dtype
    python scripts/convert.py --checkpoint_path model.safetensors --output_path ./converted --dtype fp16

    # List supported model types
    python scripts/convert.py --list
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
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
        help="Path to the source checkpoint file (.safetensors, .ckpt, .pt)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        help="Directory where the converted model will be saved",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        help=(
            "Model architecture type. If not specified, will be auto-detected "
            "from checkpoint structure. Options: flux, sd3, wan, "
            "stable_diffusion_v1, stable_diffusion_v2, "
            "stable_diffusion_xl_base, hunyuan_video, cogvideox, etc."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["fp16", "bf16", "fp32"],
        default=None,
        help="Target dtype for the converted weights",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all supported model types and exit",
    )

    # Model-specific arguments
    parser.add_argument(
        "--scheduler_type",
        type=str,
        default="pndm",
        help="Scheduler type for SD v1/v2 conversion (default: pndm)",
    )
    parser.add_argument(
        "--prediction_type",
        type=str,
        choices=["epsilon", "v_prediction"],
        default=None,
        help="Prediction type for SD conversion",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=512,
        help="Image size for SD v1/v2 conversion (512 or 768)",
    )
    parser.add_argument(
        "--extract_ema",
        action="store_true",
        help="Extract EMA weights from SD checkpoint",
    )
    parser.add_argument(
        "--original_config",
        type=str,
        default=None,
        help="Path to original YAML config file (for SD conversion)",
    )
    parser.add_argument(
        "--wan_model_type",
        type=str,
        default="Wan-T2V",
        help="Wan model variant (Wan-T2V, Wan-I2V, etc.)",
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=19,
        help="Number of double transformer layers (for FLUX)",
    )
    parser.add_argument(
        "--num_single_layers",
        type=int,
        default=38,
        help="Number of single transformer layers (for FLUX)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation inference after conversion",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from src.converters.registry import list_converters, get_converter

    # List mode
    if args.list:
        converters = list_converters()
        print("\nSupported model types:\n")
        print(f"  {'Model Type':<30} {'Description':<40} {'Script'}")
        print(f"  {'-'*30} {'-'*40} {'-'*40}")
        for entry in converters:
            print(
                f"  {entry['model_type']:<30} "
                f"{entry['description']:<40} "
                f"{entry['diffusers_script']}"
            )
        print()
        return

    # Validate required arguments
    if not args.checkpoint_path:
        logger.error("--checkpoint_path is required (use --list to see options)")
        sys.exit(1)
    if not args.output_path:
        logger.error("--output_path is required")
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint_path)
    output_path = Path(args.output_path)

    # Step 1: Detect or use provided model type
    if args.model_type is None:
        logger.info("Auto-detecting model type from checkpoint...")
        from src.detection.identifier import identify_checkpoint_format

        detection = identify_checkpoint_format(checkpoint_path)
        model_type = detection["model_type"]
        logger.info(
            "Detected: %s (keys=%d, inpainting=%s)",
            model_type,
            detection["num_keys"],
            detection["is_inpainting"],
        )
    else:
        model_type = args.model_type
        logger.info("Using specified model type: %s", model_type)

    # Step 2: Get converter
    converter_entry = get_converter(model_type)
    if converter_entry is None:
        logger.error("No converter available for model type: %s", model_type)
        sys.exit(1)

    logger.info("Using converter: %s", converter_entry["description"])

    # Step 3: Run conversion
    if model_type in ("stable_diffusion_v1", "stable_diffusion_v2"):
        from src.converters.stable_diffusion import convert_stable_diffusion

        result = convert_stable_diffusion(
            checkpoint_path=str(checkpoint_path),
            output_path=str(output_path),
            dtype=args.dtype,
            scheduler_type=args.scheduler_type,
            prediction_type=args.prediction_type,
            image_size=args.image_size,
            extract_ema=args.extract_ema,
            original_config_file=args.original_config,
        )
    elif model_type in ("stable_diffusion_xl_base", "stable_diffusion_xl_refiner"):
        from src.converters.sdxl import convert_sdxl

        result = convert_sdxl(
            checkpoint_path=str(checkpoint_path),
            output_path=str(output_path),
            dtype=args.dtype,
        )
    elif model_type == "flux":
        from src.converters.flux import convert_flux

        result = convert_flux(
            checkpoint_path=str(checkpoint_path),
            output_path=str(output_path),
            dtype=args.dtype,
            num_layers=args.num_layers,
            num_single_layers=args.num_single_layers,
        )
    elif model_type == "sd3":
        from src.converters.sd3 import convert_sd3

        result = convert_sd3(
            checkpoint_path=str(checkpoint_path),
            output_path=str(output_path),
            dtype=args.dtype,
        )
    elif model_type == "wan":
        from src.converters.wan import convert_wan

        result = convert_wan(
            checkpoint_path=str(checkpoint_path),
            output_path=str(output_path),
            dtype=args.dtype,
            model_type=args.wan_model_type,
        )
    else:
        logger.error(
            "Converter for '%s' is registered but not yet implemented in "
            "this CLI. Use the diffusers script directly: %s",
            model_type,
            converter_entry["diffusers_script"],
        )
        sys.exit(1)

    logger.info("Conversion complete. Output: %s", result)

    # Step 4: Optional validation
    if args.validate:
        from src.utils.validation import validate_conversion

        logger.info("Running validation...")
        validation = validate_conversion(output_path)
        if validation["success"]:
            logger.info(
                "Validation passed. Output shape: %s", validation["output_shape"]
            )
        else:
            logger.warning("Validation failed: %s", validation.get("error", "unknown"))

    logger.info("Done.")


if __name__ == "__main__":
    main()
