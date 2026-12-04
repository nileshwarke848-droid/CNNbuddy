import pytest

from app.model_limits import ENV_MAX_PARAMETERS, estimate_model_parameters


def test_parameter_estimator_counts_small_and_large_models_and_refuses_above_the_ceiling(monkeypatch):
    tiny = [
        {"type": "flatten", "params": {}},
        {"type": "dense", "params": {"units": 10}},
    ]
    assert estimate_model_parameters(tiny, num_classes=10, in_channels=1, input_size=28) == 7850

    big = [
        {"type": "flatten", "params": {}},
        {"type": "dense", "params": {"units": 2048}},
    ]
    # The owner raised the ceiling to 10 billion (2026-12-04), so a model the old
    # five-million cap refused is now counted, and whether it can run is decided by
    # the memory check in test_model_size.py rather than by a fixed number.
    assert estimate_model_parameters(big, num_classes=10, in_channels=3, input_size=64) > 5_000_000

    monkeypatch.setenv(ENV_MAX_PARAMETERS, "1000000")
    with pytest.raises(ValueError, match=ENV_MAX_PARAMETERS):
        estimate_model_parameters(big, num_classes=10, in_channels=3, input_size=64)


def test_parameter_estimator_rejects_out_of_range_block_settings():
    with pytest.raises(ValueError, match="2,048 units"):
        estimate_model_parameters([{"type": "dense", "params": {"units": 4096}}])
