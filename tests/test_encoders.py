import pytest

from tissueselect.features.encoders import DEFAULT_ENCODER, ENCODERS, get_spec


def test_default_is_phikon_and_ungated():
    spec = get_spec(DEFAULT_ENCODER)
    assert spec.hub_id == "owkin/phikon-v2"
    assert spec.dim == 1024
    assert not spec.gated


def test_registry_entries_are_consistent():
    for name, spec in ENCODERS.items():
        assert spec.name == name
        assert spec.library in {"transformers", "timm"}
        assert spec.dim > 0


def test_unknown_encoder_lists_choices():
    with pytest.raises(ValueError, match="phikon_v2"):
        get_spec("resnet_from_2015")
