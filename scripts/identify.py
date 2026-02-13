#!/usr/bin/env python3
"""
Identify the format and architecture of a checkpoint file.

Analyzes a checkpoint's state dict to determine the model type,
whether it's an inpainting model, and which conversion path to use.

Usage:
    python scripts/identify.py --checkpoint_path model.safetensors

    python scripts/identify.py --checkpoint_path model.ckpt --verbose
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
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the checkpoint file to identify",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed key analysis",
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

    from src.detection.identifier import identify_checkpoint_format, load_state_dict
    from src.converters.registry import get_converter

    try:
        result = identify_checkpoint_format(args.checkpoint_path)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)

    # Add converter info
    converter = get_converter(result["model_type"])
    if converter:
        result["converter_script"] = converter["diffusers_script"]
        result["converter_description"] = converter["description"]

    if args.json_output:
        # Convert non-serializable values
        output = {k: str(v) if not isinstance(v, (str, int, bool, float)) else v
                  for k, v in result.items()}
        print(json.dumps(output, indent=2))
    else:
        print(f"\nCheckpoint Analysis: {Path(args.checkpoint_path).name}")
        print("=" * 60)
        print(f"  Model Type:     {result['model_type']}")
        print(f"  File Format:    {result['file_format']}")
        print(f"  State Dict Keys: {result['num_keys']}")
        print(f"  Inpainting:     {result['is_inpainting']}")
        if converter:
            print(f"  Converter:      {converter['description']}")
            print(f"  Script:         {converter['diffusers_script']}")
        print()

    if args.verbose:
        state_dict = load_state_dict(args.checkpoint_path)
        print("Sample keys (first 20):")
        for i, key in enumerate(sorted(state_dict.keys())[:20]):
            shape = tuple(state_dict[key].shape)
            dtype = state_dict[key].dtype
            print(f"  {key}: {shape} ({dtype})")
        print(f"  ... ({len(state_dict)} total keys)")


if __name__ == "__main__":
    main()
