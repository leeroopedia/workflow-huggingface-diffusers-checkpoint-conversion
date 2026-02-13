"""Tests for checkpoint format detection."""

import pytest
import torch

from src.detection.identifier import (
    _check_keys_present,
    _detect_inpainting,
    _disambiguate_sd_version,
    identify_checkpoint_format,
    CHECKPOINT_KEY_NAMES,
)


class TestCheckKeysPresent:
    def test_key_present(self):
        state_dict = {"a.weight": torch.zeros(1), "b.weight": torch.zeros(1)}
        assert _check_keys_present(state_dict, ["a.weight"])

    def test_key_absent(self):
        state_dict = {"a.weight": torch.zeros(1)}
        assert not _check_keys_present(state_dict, ["c.weight"])

    def test_any_key_matches(self):
        state_dict = {"b.weight": torch.zeros(1)}
        assert _check_keys_present(state_dict, ["a.weight", "b.weight"])

    def test_empty_keys(self):
        state_dict = {"a.weight": torch.zeros(1)}
        assert not _check_keys_present(state_dict, [])


class TestDetectInpainting:
    def test_standard_model(self):
        state_dict = {
            "model.diffusion_model.input_blocks.0.0.weight": torch.zeros(320, 4, 3, 3)
        }
        assert not _detect_inpainting(state_dict)

    def test_inpainting_model(self):
        state_dict = {
            "model.diffusion_model.input_blocks.0.0.weight": torch.zeros(320, 9, 3, 3)
        }
        assert _detect_inpainting(state_dict)


class TestDisambiguateSD:
    def test_sd_v1(self):
        state_dict = {
            "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": torch.zeros(
                320, 768
            )
        }
        assert _disambiguate_sd_version(state_dict) == "stable_diffusion_v1"

    def test_sd_v2(self):
        state_dict = {
            "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": torch.zeros(
                320, 1024
            )
        }
        assert _disambiguate_sd_version(state_dict) == "stable_diffusion_v2"


class TestCheckpointKeyNames:
    def test_all_types_have_keys(self):
        for model_type, keys in CHECKPOINT_KEY_NAMES.items():
            assert isinstance(keys, list), f"{model_type} keys should be a list"
            assert len(keys) > 0, f"{model_type} should have at least one signature key"
