import pytest

from app.model_limits import estimate_model_parameters


def test_parameter_estimator_accepts_small_model_and_rejects_oversized_before_build():
    tiny = [
        {"type": "flatten", "params": {}},
        {"type": "dense", "params": {"units": 10}},
    ]
    assert estimate_model_parameters(tiny, num_classes=10, in_channels=1, input_size=28) == 7850

    oversized = [
        {"type": "flatten", "params": {}},
        {"type": "dense", "params": {"units": 2048}},
    ]
    with pytest.raises(ValueError, match="5-million-parameter"):
        estimate_model_parameters(oversized, num_classes=10, in_channels=3, input_size=64)


def test_parameter_estimator_rejects_out_of_range_block_settings():
    with pytest.raises(ValueError, match="2,048 units"):
        estimate_model_parameters([{"type": "dense", "params": {"units": 4096}}])
