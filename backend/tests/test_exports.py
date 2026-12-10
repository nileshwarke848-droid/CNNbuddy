"""Exporter contract tests — these guard the promises the UI makes:
exported code must do what the canvas does, or refuse loudly."""
import pytest

from app import export


STARTER = [
    {"type": "conv2d", "label": "Conv2D", "params": {"filters": 8, "kernel": 3, "stride": 1, "padding": 1}},
    {"type": "activation", "label": "Leaky ReLU", "params": {"kind": "leaky_relu"}},
    {"type": "maxpool", "label": "MaxPool", "params": {"size": 2, "stride": 2}},
    {"type": "flatten", "label": "Flatten", "params": {}},
    {"type": "dense", "label": "Dense", "params": {"units": 32}},
    {"type": "activation", "label": "ReLU", "params": {"kind": "relu"}},
    {"type": "dense", "label": "Dense", "params": {"units": 10}},
]
NO_FLATTEN = [
    {"type": "conv2d", "label": "Conv2D", "params": {"filters": 8, "kernel": 3, "stride": 1, "padding": 1}},
    {"type": "dense", "label": "Dense", "params": {"units": 10}},
]
RESBLOCK = [{"type": "resblock", "label": "Residual Block", "params": {"filters": 16, "stride": 1}}]
FLAT_THEN_CONV = [
    {"type": "flatten", "label": "Flatten", "params": {}},
    {"type": "conv2d", "label": "Conv2D", "params": {"filters": 4, "kernel": 3, "stride": 1, "padding": 1}},
]
UNKNOWN_GATE = [{"type": "activation", "label": "Mystery", "params": {"kind": "captum_magic"}}]


def test_onnx_export_config_normalizes_and_bounds_layers():
    config = export.validate_onnx_config(STARTER, "mnist")
    assert config["dataset"] == "mnist"
    assert config["layers"][0]["params"]["filters"] == 8
    with pytest.raises(ValueError, match="Flatten"):
        export.validate_onnx_config(FLAT_THEN_CONV, "mnist")
    with pytest.raises(ValueError, match="spreadsheet"):   # exports still refuse csv: datasets
        export.validate_onnx_config(STARTER, "csv:my_data")


def test_onnx_export_config_supports_custom_image_folders():
    config = export.validate_onnx_config(STARTER, "custom:flowers")
    assert config["dataset"] == "custom:flowers"


def test_onnx_accepts_unicode_custom_dataset_names():
    """Fixed 2026-12-08: custom slugs follow the same Unicode rules as uploads."""
    config = export.validate_onnx_config(STARTER, "custom:संस्कृत_शब्द")
    assert config["dataset"] == "custom:संस्कृत_शब्द"
    config = export.validate_onnx_config(STARTER, "custom:Español_2026")
    assert config["dataset"] == "custom:Español_2026"
    assert config["estimatedParameters"] > 0
    with pytest.raises(ValueError, match="valid custom"):
        export.validate_onnx_config(STARTER, "custom:../outside")


def test_pytorch_export_contains_architecture():
    code = export.export_pytorch_code(STARTER, "mnist")
    assert "nn.Conv2d(1, 8" in code
    assert "nn.LeakyReLU(0.1)" in code
    assert "nn.Flatten()" in code
    assert "nn.Linear(" in code
    compile(code, "model_pytorch.py", "exec")


def test_pytorch_export_auto_flattens_before_dense():
    code = export.export_pytorch_code(NO_FLATTEN, "mnist")
    assert "nn.Flatten()" in code
    assert "nn.Linear(6272, 10)" in code  # 28*28*8
    compile(code, "model_pytorch.py", "exec")


def test_keras_export_has_no_baked_in_dense_activation():
    code = export.export_keras_code(STARTER, "mnist")
    assert "layers.Dense(128" not in code  # sanity: uses real units
    assert "layers.Dense(32)" in code or "layers.Dense(32," in code
    # every Dense must be linear — the canvas applies gates explicitly
    for line in code.splitlines():
        if "layers.Dense(" in line:
            assert "activation" not in line
    assert "from_logits=True" in code
    compile(code, "model_keras.py", "exec")


def test_keras_export_auto_flattens_before_dense():
    code = export.export_keras_code(NO_FLATTEN, "mnist")
    assert "layers.Flatten()" in code
    compile(code, "model_keras.py", "exec")


def test_keras_resblock_refused_with_clear_message():
    with pytest.raises(export.KerasUnsupportedError) as ei:
        export.export_keras_code(RESBLOCK, "mnist")
    assert "Residual" in str(ei.value)


def test_pytorch_resblock_emits_skip_connection_class():
    code = export.export_pytorch_code(RESBLOCK, "mnist")
    assert "class ResidualBlock" in code
    assert "ResidualBlock(1, 16" in code
    compile(code, "model_pytorch.py", "exec")


@pytest.mark.parametrize("fn", [export.export_pytorch_code, export.export_keras_code])
def test_conv_after_flatten_refused(fn):
    with pytest.raises(ValueError) as ei:
        fn(FLAT_THEN_CONV, "mnist")
    assert "Flatten" in str(ei.value)


@pytest.mark.parametrize("fn", [export.export_pytorch_code, export.export_keras_code])
def test_csv_dataset_refused(fn):
    """Code export is picture-only. A spreadsheet model does train from the canvas
    now, so the refusal must say the export is missing — not that the canvas is ignored."""
    with pytest.raises(ValueError) as ei:
        fn(STARTER, "csv:my_data")
    assert "spreadsheet" in str(ei.value)
    assert "ignores the canvas" not in str(ei.value)


def test_keras_unknown_gate_refused():
    with pytest.raises(export.KerasUnsupportedError):
        export.export_keras_code(UNKNOWN_GATE, "mnist")


def test_keras_supported_gates_roundtrip():
    layers = [{"type": "activation", "label": g, "params": {"kind": g}} for g in
              ["relu", "leaky_relu", "elu", "selu", "gelu", "silu", "mish", "sigmoid", "tanh", "softmax", "hardtanh", "prelu"]]
    code = export.export_keras_code(layers, "mnist")
    compile(code, "model_keras.py", "exec")
