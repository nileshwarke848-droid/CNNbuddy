"""Tests for the spreadsheet-model planner — backend/app/model_limits.py.

`plan_table_model` decides, with no PyTorch involved, which canvas blocks a table
model actually uses and how wide each one is. `build_table_model` only turns that
plan into real layers, so testing the plan here is testing the model.
"""
import pytest

from app.model_limits import (DEFAULT_TABLE_HIDDEN, ENV_MAX_PARAMETERS,
                              count_table_parameters, default_table_plan,
                              estimate_table_parameters, plan_table_model)


def dense(units, label="Dense"):
    return {"type": "dense", "label": label, "params": {"units": units}}


def activation(kind, label=None):
    return {"type": "activation", "label": label or kind, "params": {"kind": kind}}


def dropout(rate=0.3):
    return {"type": "dropout", "label": "Dropout", "params": {"rate": rate}}


def chain_widths(plan):
    """Walk the plan the way PyTorch will, asserting every width lines up."""
    width = plan["width"]
    for step in plan["steps"]:
        if step["op"] == "linear":
            assert step["in"] == width, f"step {step} starts at {step['in']} but {width} numbers arrive"
            width = step["out"]
        elif step["op"] == "batchnorm":
            assert step["width"] == width
    assert width == plan["outputs"], f"plan ends at {width} but must produce {plan['outputs']}"
    return width


# ---------------------------------------------------------------------------
# Fallbacks — an empty canvas must still produce a trainable model
# ---------------------------------------------------------------------------

def test_empty_canvas_falls_back_to_the_standard_network_and_says_so():
    plan = plan_table_model([], 12, 3)
    assert plan["fallback"] is True
    assert "standard spreadsheet network" in plan["used"][0]
    assert "no Dense block" in plan["used"][0]
    expected = (12 * 64 + 64) + (64 * 64 + 64) + (64 * 3 + 3)
    assert plan["parameters"] == expected
    assert chain_widths(plan) == 3


def test_picture_only_canvas_falls_back_and_reports_what_it_could_not_use():
    layers = [
        {"type": "start", "label": "Start", "params": {}},
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 32}},
        {"type": "maxpool", "label": "MaxPool", "params": {"size": 2}},
        {"type": "resblock", "label": "Residual Block", "params": {"filters": 32}},
        {"type": "note", "label": "Note", "params": {}},
        {"type": "end", "label": "End", "params": {}},
    ]
    plan = plan_table_model(layers, 8, 2)
    assert plan["fallback"] is True
    assert len(plan["skipped"]) == 3
    assert all("picture pixels" in line for line in plan["skipped"])
    assert any("Conv2D" in line for line in plan["skipped"])


def test_markers_and_flatten_never_change_the_width():
    plan = plan_table_model([
        {"type": "start", "label": "Start", "params": {}},
        {"type": "flatten", "label": "Flatten", "params": {}},
        dense(16),
        {"type": "end", "label": "End", "params": {}},
    ], 9, 4)
    assert plan["fallback"] is False
    assert any("already flat" in line for line in plan["used"])
    assert [s["op"] for s in plan["steps"]] == ["linear", "linear"]
    assert chain_widths(plan) == 4


# ---------------------------------------------------------------------------
# Using the canvas
# ---------------------------------------------------------------------------

def test_dense_stack_is_used_in_canvas_order_with_an_answer_layer_added():
    plan = plan_table_model([dense(32), activation("relu"), dropout(0.25), dense(16)], 20, 5)
    assert plan["fallback"] is False
    assert [s["op"] for s in plan["steps"]] == ["linear", "activation", "dropout", "linear", "linear"]
    assert plan["steps"][-1]["out"] == 5
    assert any("Answer layer" in line for line in plan["used"])
    assert chain_widths(plan) == 5


def test_no_extra_answer_layer_when_the_last_dense_already_matches():
    plan = plan_table_model([dense(32), activation("relu"), dense(7)], 20, 7)
    assert [s["op"] for s in plan["steps"]] == ["linear", "activation", "linear"]
    assert not any("Answer layer" in line for line in plan["used"])
    assert chain_widths(plan) == 7


def test_number_task_produces_a_single_output_and_reports_it_plainly():
    plan = plan_table_model([dense(32)], 10, 1, task="number")
    assert plan["task"] == "number"
    assert plan["steps"][-1]["out"] == 1
    assert any("estimated number" in line for line in plan["used"])


def test_batchnorm_tracks_the_width_flowing_into_it():
    plan = plan_table_model([dense(8), {"type": "batchnorm", "label": "BatchNorm", "params": {}},
                             activation("relu"), dense(4)], 12, 4)
    bn = next(s for s in plan["steps"] if s["op"] == "batchnorm")
    assert bn["width"] == 8
    assert chain_widths(plan) == 4


def test_batchnorm_needs_at_least_two_numbers():
    plan = plan_table_model([dense(1), {"type": "batchnorm", "label": "BatchNorm", "params": {}}], 6, 2)
    assert any("at least 2 numbers" in line for line in plan["skipped"])
    assert not any(s["op"] == "batchnorm" for s in plan["steps"])


def test_softmax_is_removed_for_categories_because_scoring_applies_it():
    plan = plan_table_model([dense(16), activation("relu"), dense(3), activation("softmax", "Softmax")], 8, 3)
    assert plan["removedSoftmax"] is True
    assert plan["steps"][-1]["op"] == "linear"
    assert any("already applies it" in line for line in plan["skipped"])
    assert chain_widths(plan) == 3


def test_squashing_activations_are_refused_when_estimating_a_number():
    plan = plan_table_model([dense(16), activation("sigmoid", "Sigmoid"), activation("tanh", "Tanh")], 8, 1, task="number")
    assert not any(s["op"] == "activation" for s in plan["steps"])
    assert sum("squashes the answer" in line for line in plan["skipped"]) == 2
    assert chain_widths(plan) == 1


def test_relu_is_kept_for_both_tasks():
    for task in ("category", "number"):
        plan = plan_table_model([dense(16), activation("relu"), dense(2)], 8, 2, task=task)
        assert any(s["op"] == "activation" and s["kind"] == "relu" for s in plan["steps"])


def test_unknown_activation_is_skipped_not_guessed():
    plan = plan_table_model([dense(16), activation("banana", "Banana")], 8, 2)
    assert any("unknown activation 'banana'" in line for line in plan["skipped"])
    assert not any(s.get("kind") == "banana" for s in plan["steps"])


# ---------------------------------------------------------------------------
# Limits — clamped, not crashed
# ---------------------------------------------------------------------------

def test_dropout_rate_is_clamped_into_a_safe_range():
    plan = plan_table_model([dense(8), dropout(5.0), dropout(-2.0)], 4, 2)
    rates = [s["rate"] for s in plan["steps"] if s["op"] == "dropout"]
    assert rates == [0.9, 0.0]


def test_oversized_dense_block_is_skipped_with_a_reason():
    plan = plan_table_model([dense(9999, "Huge Dense")], 4, 2)
    assert plan["fallback"] is True          # nothing usable was left
    assert any("1–2048 units" in line for line in plan["skipped"])


def test_garbage_dense_settings_fall_back_to_the_default_width():
    plan = plan_table_model([{"type": "dense", "label": "Dense", "params": {"units": "wide"}}], 6, 2)
    assert plan["steps"][0]["out"] == 64


def test_parameter_limit_is_enforced_with_plain_words(monkeypatch):
    layers = [dense(2048), dense(2048)]
    monkeypatch.setenv(ENV_MAX_PARAMETERS, "1000000")
    with pytest.raises(ValueError) as info:
        plan_table_model(layers, 512, 2)
    message = str(info.value)
    assert "spreadsheet model" in message and "64–256 units" in message
    assert ENV_MAX_PARAMETERS in message
    assert estimate_table_parameters([dense(32)], 12, 3) == (12 * 32 + 32) + (32 * 3 + 3)


def test_count_table_parameters_matches_the_plan_and_ignores_free_layers():
    plan = default_table_plan(10, 4)
    assert count_table_parameters(plan["steps"]) == plan["parameters"]
    assert count_table_parameters([{"op": "dropout", "rate": 0.5}, {"op": "activation", "kind": "relu"}]) == 0
    assert count_table_parameters([{"op": "activation", "kind": "prelu"}]) == 1
    assert count_table_parameters([{"op": "batchnorm", "width": DEFAULT_TABLE_HIDDEN}]) == 2 * DEFAULT_TABLE_HIDDEN


def test_hidden_inputs_and_outputs_are_never_below_one():
    plan = plan_table_model([dense(4)], 0, 0)
    assert plan["width"] >= 1 and plan["outputs"] >= 1
    assert chain_widths(plan) == plan["outputs"]
