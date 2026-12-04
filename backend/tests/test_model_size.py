"""How big a model may be: the 10-billion ceiling, the memory rule, and the words.

The parameter ceiling is the owner's number (10 billion, set 2026-12-04). What
actually protects a user's computer is the memory check, so these tests hold both:
the ceiling can be lowered but never raised, the arithmetic is exact, the refusal
fires only when the model cannot physically fit, and an unreadable memory size
fails open into a warning rather than a wrong refusal.
"""
import pytest

from app import model_limits
from app.lan_training import validate_job_config
from app.model_limits import (
    BYTES_PER_PARAMETER,
    ENV_MAX_PARAMETERS,
    MAX_PARAMETERS_CEILING,
    MEMORY_WARN_SHARE,
    TRAINING_MEMORY_FACTOR,
    estimate_model_parameters,
    max_parameters,
    memory_estimate,
    memory_verdict,
    plain_bytes,
    plan_table_model,
)

GB = 1024 ** 3


def _big_picture_model():
    """About 4.29 billion parameters — far past the old 5M cap, under the ceiling."""
    return [
        {"type": "conv2d", "params": {"filters": 512, "kernel": 11, "stride": 1, "padding": 5}},
        {"type": "flatten"},
        {"type": "dense", "params": {"units": 2048}},
    ]


# ---------------------------------------------------------------------------
# The ceiling
# ---------------------------------------------------------------------------

def test_the_ceiling_is_ten_billion():
    assert MAX_PARAMETERS_CEILING == 10_000_000_000
    assert max_parameters() == MAX_PARAMETERS_CEILING


@pytest.mark.parametrize("raw,expected", [
    ("1000", 1000),
    ("1_000_000", 1_000_000),
    ("5,000,000", 5_000_000),
    ("  250000  ", 250_000),
])
def test_the_owner_can_lower_the_ceiling(monkeypatch, raw, expected):
    monkeypatch.setenv(ENV_MAX_PARAMETERS, raw)
    assert max_parameters() == expected


@pytest.mark.parametrize("raw", ["", "   ", "abc", "0", "-5", "1e9", "nan"])
def test_a_nonsense_setting_falls_back_to_the_ceiling(monkeypatch, raw):
    monkeypatch.setenv(ENV_MAX_PARAMETERS, raw)
    assert max_parameters() == MAX_PARAMETERS_CEILING


def test_the_ceiling_can_never_be_raised_above_ten_billion(monkeypatch):
    monkeypatch.setenv(ENV_MAX_PARAMETERS, "999999999999999")
    assert max_parameters() == MAX_PARAMETERS_CEILING


def test_a_model_the_old_cap_refused_is_now_counted_not_blocked():
    total = estimate_model_parameters(_big_picture_model(), num_classes=10, in_channels=3, input_size=64)
    assert 5_000_000 < total < MAX_PARAMETERS_CEILING
    assert total > 4_000_000_000


def test_the_ceiling_still_refuses_and_says_how_to_raise_it(monkeypatch):
    monkeypatch.setenv(ENV_MAX_PARAMETERS, "1000000")
    with pytest.raises(ValueError) as info:
        estimate_model_parameters(_big_picture_model(), num_classes=10, in_channels=3, input_size=64)
    message = str(info.value)
    assert ENV_MAX_PARAMETERS in message
    assert "1,000,000" in message
    assert "while training" in message


def test_the_spreadsheet_planner_uses_the_same_ceiling(monkeypatch):
    monkeypatch.setenv(ENV_MAX_PARAMETERS, "1000")
    layers = [{"type": "dense", "params": {"units": 512}}, {"type": "dense", "params": {"units": 4}}]
    with pytest.raises(ValueError) as info:
        plan_table_model(layers, 200, 4, task="category")
    assert "spreadsheet model" in str(info.value)
    assert "64–256 units" in str(info.value)


# ---------------------------------------------------------------------------
# The memory arithmetic
# ---------------------------------------------------------------------------

def test_memory_arithmetic_is_exact():
    estimate = memory_estimate(1_000_000)
    assert estimate["weightBytes"] == 1_000_000 * BYTES_PER_PARAMETER
    assert estimate["trainingBytes"] == 1_000_000 * BYTES_PER_PARAMETER * TRAINING_MEMORY_FACTOR
    assert estimate["weights"] == "3.8 MB"
    assert estimate["training"] == "15.3 MB"


def test_ten_billion_parameters_is_about_forty_gigabytes_of_weights():
    estimate = memory_estimate(MAX_PARAMETERS_CEILING)
    assert estimate["weights"] == "37.3 GB"
    assert estimate["training"] == "149 GB"


def test_negative_and_zero_sizes_are_harmless():
    assert memory_estimate(0)["trainingBytes"] == 0
    assert memory_estimate(-5)["weightBytes"] == 0


@pytest.mark.parametrize("count,expected", [
    (0, "0 bytes"),
    (1023, "1,023 bytes"),
    (1536, "1.5 KB"),
    (16_000_000, "15.3 MB"),
    (40 * GB, "40 GB"),
])
def test_plain_bytes_reads_like_a_sentence(count, expected):
    assert plain_bytes(count) == expected


# ---------------------------------------------------------------------------
# The refusal is about physics, not policy
# ---------------------------------------------------------------------------

def test_nothing_is_said_for_a_small_model(monkeypatch):
    monkeypatch.setattr(model_limits, "total_ram_bytes", lambda: 8 * GB)
    warnings, refusal, estimate = memory_verdict(618)
    assert warnings == [] and refusal is None
    assert estimate["ram"] == "8 GB"
    assert estimate["shareOfRam"] == 0.0


def test_a_model_that_fits_comfortably_is_allowed(monkeypatch):
    monkeypatch.setattr(model_limits, "total_ram_bytes", lambda: 16 * GB)
    warnings, refusal, _estimate = memory_verdict(50_000_000)   # 763 MB while training
    assert refusal is None and warnings == []


def test_a_model_that_eats_most_of_the_memory_warns_but_proceeds(monkeypatch):
    monkeypatch.setattr(model_limits, "total_ram_bytes", lambda: 1 * GB)
    parameters = int(1 * GB * MEMORY_WARN_SHARE * 1.2 / (BYTES_PER_PARAMETER * TRAINING_MEMORY_FACTOR))
    warnings, refusal, _estimate = memory_verdict(parameters)
    assert refusal is None
    assert len(warnings) == 1 and "slow" in warnings[0]


def test_a_model_that_cannot_fit_is_refused_with_the_numbers(monkeypatch):
    monkeypatch.setattr(model_limits, "total_ram_bytes", lambda: 4 * GB)
    warnings, refusal, estimate = memory_verdict(10_000_000_000)
    assert warnings == []
    assert refusal is not None
    assert "149 GB" in refusal and "4 GB" in refusal
    assert "every 1 million parameters" in refusal
    assert estimate["shareOfRam"] == 37.25


def test_an_unreadable_memory_size_fails_open_into_a_warning(monkeypatch):
    monkeypatch.setattr(model_limits, "total_ram_bytes", lambda: None)
    warnings, refusal, estimate = memory_verdict(10_000_000_000)
    assert refusal is None, "an unreadable memory size must never become a refusal"
    assert estimate["ram"] is None and estimate["shareOfRam"] is None
    assert len(warnings) == 1
    assert "could not read this computer's memory" in warnings[0]
    assert "149 GB" in warnings[0]


def test_the_real_memory_reader_returns_a_plausible_number_or_none():
    ram = model_limits.total_ram_bytes()
    assert ram is None or ram > 256 * 1024 * 1024


# ---------------------------------------------------------------------------
# Shared training keeps its own, much lower limit — other people's computers
# ---------------------------------------------------------------------------

def test_shared_training_still_refuses_over_five_million_and_says_why():
    layers = [
        {"type": "conv2d", "params": {"filters": 128, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "flatten"},
        {"type": "dense", "params": {"units": 512}},
    ]
    with pytest.raises(ValueError) as info:
        validate_job_config({"dataset": "mnist", "epochs": 2, "batchSize": 16, "learningRate": 0.001,
                             "optimizer": "adam", "layers": layers})
    message = str(info.value)
    assert "shared training" in message
    assert "other people's computers" in message
    assert "5-million-parameter" in message


def test_the_two_limits_are_documented_as_different():
    assert MAX_PARAMETERS_CEILING > 5_000_000
    source = open(model_limits.__file__, encoding="utf-8").read()
    assert "lan_training.py" in source, "the module must point at the separate shared-training limit"
