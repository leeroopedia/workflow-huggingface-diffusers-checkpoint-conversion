#!/usr/bin/env python3
"""
Validate a converted model by running inference.

Loads the converted model and runs a quick inference pass to confirm
the conversion produced a working model. Optionally compares output
against a reference model.

Usage:
    python scripts/validate.py --model_path ./converted_model

    python scripts/validate.py \\
        --model_path ./converted_model \\
        --reference_path stable-diffusion-v1-5/stable-diffusion-v1-5 \\
        --prompt "a photo of a cat"
"""

import argparse
import json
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
        "--model_path",
        type=str,
        required=True,
        help="Path to the converted Diffusers model to validate",
    )
    parser.add_argument(
        "--reference_path",
        type=str,
        default=None,
        help="Path or HF ID of a reference model for comparison",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="a photo of a cat",
        help="Text prompt for validation inference",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=2,
        help="Number of denoising steps (low value for speed)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output results as JSON",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from src.utils.validation import validate_conversion

    result = validate_conversion(
        converted_path=args.model_path,
        reference_path=args.reference_path,
        prompt=args.prompt,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
    )

    if args.json_output:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"\nValidation Results: {args.model_path}")
        print("=" * 50)
        print(f"  Success:      {result['success']}")
        if result["success"]:
            print(f"  Output Shape: {result['output_shape']}")
        if "mae" in result:
            print(f"  MAE:          {result['mae']:.6f}")
            print(f"  Within Tol:   {result['within_tolerance']}")
        if "error" in result:
            print(f"  Error:        {result['error']}")
        print()

    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
