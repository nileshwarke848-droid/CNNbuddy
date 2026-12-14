import json

from app.model_metadata import (
    architecture_signature,
    matching_model_metadata,
    metadata_path,
    read_model_metadata,
    write_model_metadata,
)


def test_model_metadata_binds_weights_to_dataset_architecture_and_content(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"safe-test-state-dict-placeholder")
    layers = [
        {"id": "canvas-ui-id", "type": "conv2d", "label": "Convolution", "params": {"filters": 8, "kernel": 3}},
        {"id": "other-ui-id", "type": "dense", "params": {"units": 10}},
    ]

    labels = [str(index) for index in range(10)]
    recorded = write_model_metadata(str(model), "mnist", layers, labels)

    assert recorded["provenance"] == "trained"
    assert matching_model_metadata(str(model), "mnist", layers, labels) == recorded
    assert matching_model_metadata(str(model), "fashion", layers, labels) is None
    assert matching_model_metadata(str(model), "mnist", layers, list(reversed(labels))) is None
    assert matching_model_metadata(str(model), "mnist", [layers[0]], labels) is None
    assert matching_model_metadata(str(model), "mnist", [
        layers[0], {**layers[1], "params": {"units": 11}},
    ], labels) is None
    assert recorded["layers"] == architecture_signature(layers)
    assert "canvas-ui-id" not in json.dumps(recorded)
    assert "Convolution" not in json.dumps(recorded)

    model.write_bytes(b"different safe state dict")
    assert read_model_metadata(str(model)) is None
    assert matching_model_metadata(str(model), "mnist", layers, labels) is None


def test_metadata_fails_closed_for_missing_malformed_oversized_or_unknown_sidecar(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    sidecar = metadata_path(str(model))

    assert read_model_metadata(str(model)) is None
    model.write_bytes(b"weights")
    with open(sidecar, "w", encoding="utf-8") as out:
        out.write("not JSON")
    assert read_model_metadata(str(model)) is None

    with open(sidecar, "w", encoding="utf-8") as out:
        json.dump({"schema": 999, "dataset": "mnist", "layers": [],
                   "sha256": "0" * 64, "provenance": "trained"}, out)
    assert read_model_metadata(str(model)) is None


def test_legacy_sidecar_without_class_label_binding_fails_closed(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    recorded = write_model_metadata(
        str(model), "mnist", [{"type": "relu", "params": {}}],
        [str(index) for index in range(10)],
    )
    legacy = {key: value for key, value in recorded.items()
              if key != "classNamesSha256"}
    legacy["schema"] = 1
    with open(metadata_path(str(model)), "w", encoding="utf-8") as sidecar:
        json.dump(legacy, sidecar)

    assert read_model_metadata(str(model)) is None


def test_architecture_signature_refuses_unbounded_or_non_json_layer_settings():
    import pytest

    with pytest.raises(ValueError, match="128 layers"):
        architecture_signature([{"type": "relu", "params": {}}] * 129)
    with pytest.raises(ValueError, match="plain finite JSON"):
        architecture_signature([{"type": "dense", "params": {"units": float("nan")}}])
