"""Global Average Pooling and the SE (channel-attention) block.

Two new picture blocks that must agree in four places at once: the shape
simulator (what the canvas shows), the parameter guard (what training allows),
the code exporters (what the user downloads) and the table planner (what a
spreadsheet model politely refuses). All of it is pure Python — no PyTorch.
"""
import pytest

from app import export
from app.model_limits import estimate_model_parameters, plan_table_model
from app.shapes import final_linear_size, simulate_shapes

CONV16 = {"type": "conv2d", "label": "Conv2D", "params": {"filters": 16, "kernel": 3, "stride": 1, "padding": 1}}
CONV64 = {"type": "conv2d", "label": "Conv2D", "params": {"filters": 64, "kernel": 3, "stride": 1, "padding": 1}}
POOL = {"type": "maxpool", "label": "MaxPool", "params": {"size": 2, "stride": 2}}
GAP = {"type": "gap", "label": "Global Avg Pool", "params": {}}
SE = {"type": "seblock", "label": "SE Block", "params": {"reduction": 8}}
FLAT = {"type": "flatten", "label": "Flatten", "params": {}}
DENSE10 = {"type": "dense", "label": "Dense", "params": {"units": 10}}


# ---------------------------------------------------------------- shapes ----

def test_global_average_pooling_collapses_the_grid_to_one_by_one():
    steps = simulate_shapes([CONV64, POOL, GAP, DENSE10], in_channels=3, input_size=32)
    assert steps[2]["inShape"] == "16×16×64"
    assert steps[2]["outShape"] == "1×1×64"
    # the Dense after it reads one number per feature map, not the whole grid
    assert steps[3]["inShape"] == "64"
    assert final_linear_size([CONV64, POOL, GAP, DENSE10], in_channels=3, input_size=32) == 10


def test_global_average_pooling_is_why_photo_models_stay_small():
    with_gap = estimate_model_parameters([CONV64, POOL, GAP, DENSE10], num_classes=10, in_channels=3, input_size=64)
    with_flatten = estimate_model_parameters([CONV64, POOL, FLAT, DENSE10], num_classes=10, in_channels=3, input_size=64)
    assert with_flatten / with_gap > 5


def test_se_block_leaves_the_shape_untouched():
    steps = simulate_shapes([CONV16, SE, POOL, GAP, DENSE10], in_channels=3, input_size=32)
    assert steps[1]["inShape"] == steps[1]["outShape"] == "32×32×16"
    assert steps[2]["outShape"] == "16×16×16"
    assert steps[3]["outShape"] == "1×1×16"


def test_new_blocks_after_flatten_are_reported_not_invented():
    steps = simulate_shapes([CONV16, FLAT, GAP, SE], in_channels=3, input_size=32)
    # the canvas shows the flat width rather than pretending a grid is still there
    assert steps[2]["outShape"] == str(16 * 32 * 32)
    assert steps[3]["outShape"] == str(16 * 32 * 32)


# ----------------------------------------------------------- parameter guard ----

def test_se_gate_parameters_are_counted():
    base = estimate_model_parameters([CONV16, POOL, FLAT, DENSE10], num_classes=10, in_channels=3, input_size=32)
    with_se = estimate_model_parameters([CONV16, SE, POOL, FLAT, DENSE10], num_classes=10, in_channels=3, input_size=32)
    hidden = max(2, 16 // 8)
    expected = 16 * hidden + hidden + hidden * 16 + 16
    assert with_se - base == expected


def test_global_average_pooling_adds_no_parameters():
    assert (estimate_model_parameters([CONV16, GAP, DENSE10], num_classes=10, in_channels=3, input_size=32)
            == estimate_model_parameters([CONV16, POOL, GAP, DENSE10], num_classes=10, in_channels=3, input_size=32))


def test_se_reduction_must_stay_sane():
    with pytest.raises(ValueError, match="between 2 and 64"):
        estimate_model_parameters([CONV16, {"type": "seblock", "label": "SE", "params": {"reduction": 1}}, DENSE10],
                                 num_classes=10, in_channels=3, input_size=32)
    with pytest.raises(ValueError, match="between 2 and 64"):
        estimate_model_parameters([CONV16, {"type": "seblock", "label": "SE", "params": {"reduction": 999}}, DENSE10],
                                 num_classes=10, in_channels=3, input_size=32)


def test_new_blocks_after_flatten_are_refused_before_training_starts():
    with pytest.raises(ValueError, match="Global Average Pooling can't come after Flatten"):
        estimate_model_parameters([CONV16, FLAT, GAP, DENSE10], num_classes=10, in_channels=3, input_size=32)
    with pytest.raises(ValueError, match="Squeeze-and-Excitation can't come after Flatten"):
        estimate_model_parameters([CONV16, FLAT, SE, DENSE10], num_classes=10, in_channels=3, input_size=32)


# ------------------------------------------------------------------ export ----

def test_pytorch_export_emits_the_se_block_class_and_the_pooling():
    code = export.export_pytorch_code([CONV16, SE, POOL, CONV64, GAP, DENSE10], "cifar10")
    assert code.count("class SEBlock(nn.Module):") == 1
    assert "SEBlock(16, reduction=8)" in code
    assert "nn.AdaptiveAvgPool2d(1)" in code
    assert "nn.Flatten()," in code
    assert "nn.Linear(64, 10)" in code
    assert "nn.Linear(4096" not in code


def test_pytorch_export_leaves_the_se_class_out_when_it_is_not_used():
    code = export.export_pytorch_code([CONV16, POOL, GAP, DENSE10], "cifar10")
    assert "class SEBlock" not in code
    assert "nn.AdaptiveAvgPool2d(1)" in code


def test_keras_export_supports_global_average_pooling():
    code = export.export_keras_code([CONV16, POOL, CONV64, GAP, DENSE10], "cifar10")
    assert "layers.GlobalAveragePooling2D()" in code
    assert "layers.Dense(10)" in code
    assert "layers.Flatten()" not in code      # GAP already flattens


def test_keras_export_refuses_the_se_block_with_a_way_forward():
    with pytest.raises(export.KerasUnsupportedError) as info:
        export.export_keras_code([CONV16, SE, GAP, DENSE10], "cifar10")
    message = str(info.value)
    assert "SE Block" in message               # names the block, not just "unsupported"
    assert "Keras Sequential" in message       # says why
    assert "Export PyTorch" in message         # and what to do instead


def test_exporters_refuse_a_new_block_after_flatten():
    with pytest.raises(ValueError, match="Flatten"):
        export.export_pytorch_code([CONV16, FLAT, GAP], "cifar10")
    with pytest.raises(ValueError, match="Flatten"):
        export.export_keras_code([CONV16, FLAT, SE], "cifar10")


# ---------------------------------------------------------- table planning ----

def test_spreadsheet_models_skip_the_picture_blocks_and_say_why():
    plan = plan_table_model([CONV16, SE, GAP, {"type": "dense", "label": "Dense", "params": {"units": 32}}],
                            in_features=7, outputs=3, task="category")
    reasons = " ".join(plan["skipped"])
    assert "SE Block" in reasons and "Global Avg Pool" in reasons and "Conv2D" in reasons
    assert "picture pixels" in reasons
    assert [s["op"] for s in plan["steps"] if s["op"] == "linear"] == ["linear"] * 2
