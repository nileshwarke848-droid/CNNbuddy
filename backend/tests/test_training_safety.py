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


def test_parameter_estimator_rejects_feature_maps_that_would_exhaust_training_memory():
    from app.model_limits import MAX_FEATURE_MAP_ELEMENTS

    dense_map = [{"type": "conv2d", "params": {"filters": 512, "kernel": 1, "stride": 1, "padding": 0}}]
    with pytest.raises(ValueError, match="feature map exceeds the per-map"):
        estimate_model_parameters(dense_map, num_classes=10, in_channels=512, input_size=256)

    upsampled = [{"type": "upsample", "params": {"scale": 8}}]
    with pytest.raises(ValueError, match="feature map exceeds the per-map"):
        estimate_model_parameters(upsampled, num_classes=10, in_channels=3, input_size=320)

    assert MAX_FEATURE_MAP_ELEMENTS == 16_777_216


def test_parameter_estimator_accounts_for_batch_activations_before_training():
    from app.model_limits import MAX_TRAINING_ACTIVATION_BYTES

    one_conv = [{"type": "conv2d", "params": {"filters": 32, "kernel": 3, "stride": 1, "padding": 1}}]
    estimate_model_parameters(one_conv, in_channels=3, input_size=224, batch_size=64)
    with pytest.raises(ValueError, match="Estimated training activations.*memory guard"):
        estimate_model_parameters(one_conv, in_channels=3, input_size=224, batch_size=128)

    with pytest.raises(ValueError, match="batch size must be between 1 and 128"):
        estimate_model_parameters(one_conv, batch_size=129)
    assert MAX_TRAINING_ACTIVATION_BYTES == 512 * 1024 * 1024


def test_parameter_estimator_counts_normalization_and_prelu_parameters():
    layers = [
        {"type": "conv2d", "params": {"filters": 16, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "batchnorm", "params": {}},
        {"type": "activation", "params": {"kind": "prelu"}},
        {"type": "gap", "params": {}},
        {"type": "dense", "params": {"units": 10}},
    ]
    assert estimate_model_parameters(layers, num_classes=10, in_channels=3, input_size=32) == 651


def test_parameter_estimator_rejects_invalid_input_and_class_dimensions():
    with pytest.raises(ValueError, match="Input size"):
        estimate_model_parameters([], input_size=0)
    with pytest.raises(ValueError, match="Input channels"):
        estimate_model_parameters([], in_channels=513)
    with pytest.raises(ValueError, match="output classes"):
        estimate_model_parameters([], num_classes=0)


def test_parameter_estimator_rejects_out_of_range_block_settings():
    with pytest.raises(ValueError, match="2,048 units"):
        estimate_model_parameters([{"type": "dense", "params": {"units": 4096}}])
    with pytest.raises(ValueError, match="Residual Block settings"):
        estimate_model_parameters([{"type": "resblock", "params": {"filters": 32, "stride": 8}}])
