"""Shape simulation contract tests (the backend half of the parity contract)."""
from app.shapes import simulate_shapes, dataset_meta, final_linear_size


def test_dense_after_conv_reports_flat_product():
    steps = simulate_shapes([
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 8, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "maxpool", "label": "MaxPool", "params": {"size": 2, "stride": 2}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], in_channels=1, input_size=28)
    assert steps[-1]["inShape"] == str(14 * 14 * 8)


def test_batchnorm_after_flatten_reports_flat_dim():
    steps = simulate_shapes([
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 4, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "flatten", "label": "Flatten", "params": {}},
        {"type": "batchnorm", "label": "BatchNorm", "params": {}},
    ], in_channels=1, input_size=28)
    assert steps[-1]["inShape"] == str(28 * 28 * 4)
    assert steps[-1]["outShape"] == str(28 * 28 * 4)


def test_activation_after_flatten_reports_flat_dim():
    steps = simulate_shapes([
        {"type": "flatten", "label": "Flatten", "params": {}},
        {"type": "activation", "label": "GELU", "params": {"kind": "gelu"}},
    ], in_channels=1, input_size=28)
    assert steps[0]["outShape"] == "784"
    assert steps[1]["inShape"] == "784"


def test_markers_are_display_only():
    steps = simulate_shapes([
        {"type": "start", "label": "Start", "params": {}},
        {"type": "note", "label": "Note", "params": {"text": "x"}},
        {"type": "end", "label": "End", "params": {}},
    ], in_channels=1, input_size=28)
    assert all(s["inShape"] == "·" for s in steps)


def test_dataset_meta_matches_shared_json():
    assert dataset_meta("mnist")["input_size"] == 28
    assert dataset_meta("cifar10")["in_channels"] == 3
    assert dataset_meta("fashion")["num_classes"] == 10


def test_final_linear_size_matches_last_dense():
    size = final_linear_size([
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 4, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "dense", "label": "Dense", "params": {"units": 32}},
    ], in_channels=1, input_size=28)
    assert size == 32
