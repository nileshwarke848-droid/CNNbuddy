"""Spreadsheet code-export contract tests (stage 2c) — app/export_tables.py.

The exporter must produce a script that does what the canvas does, or refuse
loudly — the same promise every CNNbuddy exporter makes. The generated file is
executed here *without PyTorch* (torch loads only inside its functions), so
the encoding, recipe embedding and refusal paths are all testable in this
sandbox; the real training run is a manual-checklist item for a torch machine.
"""

import ast
import csv
import os
import sys

import pytest

from app import tables
from app.export_tables import TableExportError, export_table_code

# ---------------------------------------------------------------------------
# fixtures & helpers
# ---------------------------------------------------------------------------

CATEGORY_CSV = [
    ["age", "city", "y"],
    ["25", "delhi", "yes"], ["40", "pune", "no"], ["31", "delhi", "yes"],
    ["55", "pune", "no"], ["29", "mumbai", "yes"], ["61", "pune", "no"],
    ["33", "mumbai", "no"], ["47", "delhi", "yes"], ["22", "mumbai", "yes"],
    ["38", "pune", "no"], ["50", "delhi", "no"], ["27", "mumbai", "yes"],
]

NUMBER_CSV = [
    ["width", "weight", "days"],
    ["3.0", "10", "5"], ["4.5", "12", "7"], ["2.0", "8", "4"],
    ["6.0", "20", "12"], ["5.5", "18", "10"], ["1.5", "6", "3"],
    ["4.0", "14", "8"], ["3.5", "11", "6"], ["2.5", "9", "4"],
    ["5.0", "16", "9"], ["6.5", "22", "13"], ["1.0", "5", "2"],
]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def dense(units=8):
    return {"type": "dense", "label": "Dense", "params": {"units": units}}


def activation(kind="relu"):
    return {"type": "activation", "label": kind, "params": {"kind": kind}}


@pytest.fixture
def category_env(tmp_path):
    path = tmp_path / "people.csv"
    write_csv(path, CATEGORY_CSV)
    spec = tables.build_spec(str(path))
    layers = [dense(8), activation("relu"),
              {"type": "dropout", "label": "Dropout", "params": {"rate": 0.3}},
              dense(2)]
    return str(path), spec, layers


@pytest.fixture
def number_env(tmp_path):
    path = tmp_path / "shipments.csv"
    write_csv(path, NUMBER_CSV)
    spec = tables.build_spec(str(path), task="number")
    layers = [dense(6), activation("tanh"), dense(1)]
    return str(path), spec, layers


def generate(spec, layers):
    code = export_table_code(spec, layers)
    ast.parse(code)  # every generated file must at least compile
    return code


def exec_generated(code):
    ns = {"__name__": "cnnbuddy_generated_export"}
    exec(compile(code, "<generated>", "exec"), ns)
    return ns


def data_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        return [row for row in reader if any(c.strip() for c in row)]


# ---------------------------------------------------------------------------
# the generated file: structure, purity, recipe fidelity
# ---------------------------------------------------------------------------

def test_generated_script_imports_only_stdlib_at_module_level(category_env):
    _path, spec, layers = category_env
    tree = ast.parse(generate(spec, layers))
    allowed = {"argparse", "csv", "os", "random", "re", "sys", "__future__"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names = {(node.module or "").split(".")[0]}
        else:
            continue
        assert names <= allowed, f"module-level import not stdlib-only: {names}"
    # and no CNNbuddy internals leak into the generated file
    source = generate(spec, layers)
    assert "from app" not in source and "import app" not in source


def test_generated_script_executes_without_torch(category_env):
    _path, spec, layers = category_env
    ns = exec_generated(generate(spec, layers))
    assert ns["SPEC"] == spec            # recipe round-trips exactly
    assert ns["PLAN"]["steps"]            # a real plan came along
    assert callable(ns["encode_row"]) and callable(ns["train"]) and callable(ns["predict"])


def test_encode_row_matches_cnnbuddy_on_every_row(category_env):
    path, spec, layers = category_env
    ns = exec_generated(generate(spec, layers))
    for row in data_rows(path):
        assert ns["encode_row"](row, ns["SPEC"]) == tables.encode_row(row, spec)


def test_label_helpers_match_cnnbuddy(category_env):
    _path, spec, layers = category_env
    ns = exec_generated(generate(spec, layers))
    for cell in ["yes", "no", "", "unknown-group"]:
        assert ns["label_target"](cell, ns["SPEC"]) == tables.label_target(cell, spec)
    for index in [0, 1, 99]:
        assert ns["decode_label"](index, ns["SPEC"]) == tables.decode_label(index, spec)


def test_number_task_script_keeps_scaling_honest(number_env):
    path, spec, layers = number_env
    ns = exec_generated(generate(spec, layers))
    assert ns["SPEC"]["task"] == "number"
    for row in data_rows(path):
        assert ns["encode_row"](row, ns["SPEC"]) == tables.encode_row(row, spec)
        target = ns["label_target"](row[2], ns["SPEC"])
        assert target == tables.label_target(row[2], spec)
        # round trip: scaled target comes back in the column's own units
        assert ns["unscale_number"](target, ns["SPEC"]) == pytest.approx(float(row[2]))


def test_split_offsets_are_the_saved_recipe(category_env):
    path, spec, layers = category_env
    ns = exec_generated(generate(spec, layers))
    # the script trains on exactly the held-back split CNNbuddy recorded
    assert ns["SPEC"]["trainOffsets"] == spec["trainOffsets"]
    assert ns["SPEC"]["testOffsets"] == spec["testOffsets"]
    checked = ns["require_same_file"](path)
    assert checked == len(spec["trainOffsets"]) + len(spec["testOffsets"])


# ---------------------------------------------------------------------------
# refusals — loud, with sentences a beginner can act on
# ---------------------------------------------------------------------------

def test_picture_blocks_are_reported_not_faked(category_env):
    path, spec, layers = category_env
    layers = [{"type": "conv2d", "label": "Conv2D",
               "params": {"filters": 8, "kernel": 3, "stride": 1, "padding": 1}}] + layers
    code = generate(spec, layers)
    assert "works on picture pixels" in code     # the skip reason ships in the file
    ns = exec_generated(code)
    assert any("picture pixels" in s for s in ns["PLAN"]["skipped"])


def test_wrong_file_refuses_instead_of_training_on_bad_rows(category_env):
    _path, spec, layers = category_env
    ns = exec_generated(generate(spec, layers))
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False,
                                     newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["totally", "different", "header"],
                                 ["1", "2", "3"]])
        other = f.name
    try:
        with pytest.raises(SystemExit, match="different columns"):
            ns["require_same_file"](other)
    finally:
        os.unlink(other)


def test_changed_file_refuses_instead_of_pointing_at_wrong_rows(category_env, tmp_path):
    path, spec, layers = category_env
    ns = exec_generated(generate(spec, layers))
    # same header, but the rows are gone (file replaced with a stub)
    stub = tmp_path / "stub.csv"
    write_csv(stub, CATEGORY_CSV[:3])
    with pytest.raises(SystemExit, match="changed since the recipe"):
        ns["require_same_file"](str(stub))


def test_missing_spreadsheet_is_a_clear_error(category_env, tmp_path):
    _path, spec, layers = category_env
    ns = exec_generated(generate(spec, layers))
    import subprocess
    script = tmp_path / "exported.py"
    script.write_text(generate(spec, layers), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(script), "--csv", "nope.csv"],
                          capture_output=True, text=True)
    assert proc.returncode != 0
    assert "Spreadsheet not found" in (proc.stdout + proc.stderr)


def test_empty_canvas_exports_the_standard_network_and_says_so(category_env):
    _path, spec, layers = category_env
    code = generate(spec, [])
    assert "standard small spreadsheet network" in code
    assert "no Dense block" in code


def test_all_table_block_kinds_are_planned_and_supported(tmp_path):
    path = tmp_path / "mixed.csv"
    write_csv(path, CATEGORY_CSV)
    spec = tables.build_spec(str(path))
    layers = [
        dense(16), activation("gelu"),
        {"type": "batchnorm", "label": "BatchNorm", "params": {}},
        {"type": "groupnorm", "label": "GroupNorm", "params": {"groups": 4}},
        {"type": "dropout", "label": "Dropout", "params": {"rate": 0.2}},
        {"type": "alphadropout", "label": "Alpha Dropout", "params": {"rate": 0.1}},
        {"type": "gaussnoise", "label": "Noise", "params": {"std": 0.05}},
        dense(2),
    ]
    ns = exec_generated(generate(spec, layers))
    ops = {s["op"] for s in ns["PLAN"]["steps"]}
    assert ops <= {"linear", "activation", "batchnorm", "layernorm",
                   "dropout", "alphadropout", "noise"}
    # the torch-side builder must know every op the plan uses (string-level
    # contract — the real build runs on a torch machine, see the checklist)
    body = generate(spec, layers)
    for token in ["BatchNorm1d", "LayerNorm", "AlphaDropout", "GaussianNoise", "GELU"]:
        assert token in body


def test_refuses_when_recipe_is_missing_or_empty():
    with pytest.raises(TableExportError, match="no recipe yet"):
        export_table_code({}, [dense()])
    with pytest.raises(TableExportError, match="nothing to export"):
        export_table_code({"columns": [{"kind": "skipped"}], "featureCount": 0,
                           "task": "category"}, [dense()])
