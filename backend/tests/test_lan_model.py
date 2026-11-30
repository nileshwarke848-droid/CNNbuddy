import uuid

import pytest

from app.lan_model import BUNDLE_FORMAT, install_bundle, parse_current_layers, validate_bundle_metadata


def _bundle(**overrides):
    value = {
        "format": BUNDLE_FORMAT,
        "version": 1,
        "session_id": uuid.uuid4().hex,
        "dataset": "mnist",
        "layers": [{"type": "flatten", "label": "Flatten", "params": {}},
                   {"type": "dense", "label": "Ten classes", "params": {"units": 10}}],
        "training": {"epochs": 3, "batchSize": 16, "learningRate": 0.001, "optimizer": "adam"},
        "metrics": {"accuracy": 0.91, "valAccuracy": 0.89},
        "torch_version": "2.5.1+cpu",
        "model_spec": {"inputChannels": 1, "inputSize": 28, "numClasses": 10},
        "preprocessing": "mnist-to-tensor-normalize-0.1307-0.3081-v1",
        "model_state_dict": {"linear.weight": "placeholder", "linear.bias": "placeholder"},
    }
    value.update(overrides)
    return value


def test_bundle_metadata_is_normalized_and_validated():
    metadata = validate_bundle_metadata(_bundle())
    assert metadata["dataset"] == "mnist"
    assert metadata["settings"]["epochs"] == 3
    assert metadata["estimatedParameters"] > 0
    assert metadata["metrics"]["valAccuracy"] == 0.89


def test_bundle_rejects_wrong_version_and_malformed_metrics():
    with pytest.raises(ValueError, match="not a supported"):
        validate_bundle_metadata(_bundle(version=2))
    with pytest.raises(ValueError, match="metric"):
        validate_bundle_metadata(_bundle(metrics={"accuracy": float("nan"), "valAccuracy": 0.5}))
    with pytest.raises(ValueError, match="missing required metadata"):
        validate_bundle_metadata({**_bundle(), "arbitrary": True})
    with pytest.raises(ValueError, match="input shape"):
        validate_bundle_metadata(_bundle(model_spec={"inputChannels": 3, "inputSize": 32, "numClasses": 10}))
    with pytest.raises(ValueError, match="preprocessing"):
        validate_bundle_metadata(_bundle(preprocessing="unknown-v99"))


def test_match_mode_refuses_different_architecture_before_touching_weights(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"existing local weights")
    bundle = _bundle()
    with pytest.raises(ValueError, match="does not match the current project"):
        install_bundle(bundle, str(model_path), mode="match", current_dataset="mnist",
                       current_layers=[{"type": "flatten"}, {"type": "dense", "params": {"units": 8}}])
    assert model_path.read_bytes() == b"existing local weights"
    assert not (tmp_path / "model.pt.previous").exists()


def test_match_mode_requires_same_dataset(tmp_path):
    bundle = _bundle(dataset="cifar10", layers=[{"type": "flatten"}, {"type": "dense", "params": {"units": 10}}],
                     model_spec={"inputChannels": 3, "inputSize": 32, "numClasses": 10},
                     preprocessing="cifar10-to-tensor-normalize-0.4914-0.4822-0.4465-v1")
    with pytest.raises(ValueError, match="does not match the current project"):
        install_bundle(bundle, str(tmp_path / "model.pt"), mode="match", current_dataset="mnist",
                       current_layers=bundle["layers"])


def test_current_architecture_json_is_bounded_and_well_formed():
    assert parse_current_layers('[{"type":"flatten"}]') == [{"type": "flatten"}]
    with pytest.raises(ValueError, match="could not be read"):
        parse_current_layers("not-json")
    with pytest.raises(ValueError, match="too large"):
        parse_current_layers(" " * (64 * 1024 + 1))
