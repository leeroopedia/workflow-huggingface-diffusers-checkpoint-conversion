"""Tests for converter registry."""

from src.converters.registry import (
    CONVERTER_REGISTRY,
    get_converter,
    list_converters,
)


class TestConverterRegistry:
    def test_registry_not_empty(self):
        assert len(CONVERTER_REGISTRY) > 0

    def test_all_entries_have_required_keys(self):
        required = {"description", "module", "function", "diffusers_script"}
        for model_type, entry in CONVERTER_REGISTRY.items():
            missing = required - set(entry.keys())
            assert not missing, (
                f"Registry entry '{model_type}' missing keys: {missing}"
            )

    def test_get_converter_known(self):
        entry = get_converter("flux")
        assert entry is not None
        assert entry["description"] == "FLUX.1 (Schnell, Dev, variants)"

    def test_get_converter_unknown(self):
        entry = get_converter("nonexistent_model")
        assert entry is None

    def test_list_converters(self):
        converters = list_converters()
        assert len(converters) > 0
        for c in converters:
            assert "model_type" in c
            assert "description" in c
            assert "diffusers_script" in c

    def test_core_types_registered(self):
        core_types = [
            "stable_diffusion_v1",
            "flux",
            "sd3",
            "wan",
            "stable_diffusion_xl_base",
        ]
        for t in core_types:
            assert t in CONVERTER_REGISTRY, f"{t} should be in registry"
