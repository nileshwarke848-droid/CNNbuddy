"""Tests for table (spreadsheet) models — backend/app/tables.py.

Everything here is PyTorch-free on purpose: reading a spreadsheet, deciding what
each column means, turning rows into numbers, checking a new file against what
the model learned, and writing answers back out are the parts that must be right
even on a machine with no AI engine installed.
"""
import json
import os

import pytest

from app import tables


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SALES_HEADER = "age,city,notes,spend,churned\n"
SALES_ROWS = [
    "31,Nagpur,loved it,120.5,no\n",
    "45,Pune,broken item,10,yes\n",
    "22,Nagpur,,300.25,no\n",
    "67,Mumbai,late delivery,55.0,yes\n",
    "34,Pune,fine,999.99,no\n",
    "19,Mumbai,loved it,2,yes\n",
    "50,Nagpur,refund asked,480,no\n",
    "28,Pune,,75.5,no\n",
    "41,Mumbai,broken item,150,yes\n",
    "36,Nagpur,fine,20.75,no\n",
]


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(header)
        handle.writelines(rows)
    return str(path)


@pytest.fixture
def sales(tmp_path):
    return write_csv(tmp_path / "sales.csv", SALES_HEADER, SALES_ROWS)


@pytest.fixture
def table_root(tmp_path, monkeypatch):
    root = tmp_path / "tables"
    root.mkdir()
    monkeypatch.setattr(tables, "TABLE_ROOT", str(root))
    return str(root)


# ---------------------------------------------------------------------------
# Number parsing
# ---------------------------------------------------------------------------

def test_to_number_understands_plain_money_and_percent():
    assert tables.to_number("12") == 12.0
    assert tables.to_number(" -3.5 ") == -3.5
    assert tables.to_number("$1,234.50") == 1234.5
    assert tables.to_number("₹999") == 999.0
    assert tables.to_number("12%") == 12.0


def test_to_number_refuses_text_and_ambiguous_formats():
    assert tables.to_number("") is None
    assert tables.to_number(None) is None
    assert tables.to_number("Nagpur") is None
    assert tables.to_number("1.234,56") is None      # European ordering is not guessed
    assert tables.to_number("12,34") is None         # ambiguous separator
    assert tables.to_number("nan") is None
    assert tables.to_number("inf") is None


def test_safe_name_keeps_every_scripts_letters():
    """Fixed 2026-12-08: Devanagari and accented names survive untouched."""
    assert tables.safe_name("संस्कृत शब्द") == "संस्कृत_शब्द"
    assert tables.safe_name("Español") == "Español"
    assert tables.safe_name("lemas-sánscrito") == "lemas-sánscrito"
    assert tables.slugify("!!!") == ""
    assert tables.slugify("café") == "café"  # NFC: decomposed input normalises


def test_safe_name_strips_unsafe_characters():
    assert tables.safe_name("My Sales 2026!") == "My_Sales_2026"
    with pytest.raises(tables.TableError):
        tables.safe_name("///")


# ---------------------------------------------------------------------------
# Building a recipe from a spreadsheet
# ---------------------------------------------------------------------------

def test_build_spec_profiles_columns_and_picks_the_last_one_as_the_answer(sales):
    spec = tables.build_spec(sales)
    assert spec["task"] == "category"
    assert spec["labelColumn"] == {"name": "churned", "index": 4}
    assert spec["labels"] == ["no", "yes"]
    kinds = {c["name"]: c["kind"] for c in spec["columns"]}
    assert kinds["age"] == "number"
    assert kinds["spend"] == "number"
    assert kinds["city"] == "category"
    assert spec["rows"]["train"] + spec["rows"]["test"] == spec["rows"]["usable"] == 10
    assert spec["featureCount"] == sum(c.get("width", 0) for c in spec["columns"])
    assert spec["featureCount"] > 0


def test_word_column_becomes_yes_no_flags(sales):
    spec = tables.build_spec(sales)
    city = next(c for c in spec["columns"] if c["name"] == "city")
    assert city["vocab"] == ["Mumbai", "Nagpur", "Pune"]
    assert city["width"] == 3
    features, missing, unknown = tables.encode_row(["31", "Nagpur", "x", "1", "no"], spec)
    assert features[city["slot"]:city["slot"] + 3] == [0.0, 1.0, 0.0]
    assert (missing, unknown) == (0, 0)


def test_long_text_column_is_skipped_with_a_reason(sales):
    spec = tables.build_spec(sales)
    notes = next(c for c in spec["columns"] if c["name"] == "notes")
    assert notes["kind"] == "skipped"
    assert "free text" in notes["reason"] or "one value" in notes["reason"]
    assert any("notes" in note for note in spec["notes"])


def test_label_column_can_be_chosen_by_name_or_position(sales):
    assert tables.build_spec(sales, label="city")["labelColumn"]["name"] == "city"
    assert tables.build_spec(sales, label="CITY")["labelColumn"]["name"] == "city"
    assert tables.build_spec(sales, label="1")["labelColumn"]["name"] == "age"
    with pytest.raises(tables.TableError, match="no column called"):
        tables.build_spec(sales, label="nope")


def test_numeric_answer_with_many_values_becomes_a_number_task(tmp_path):
    path = write_csv(tmp_path / "prices.csv", "rooms,area,price\n",
                     [f"{i},{40 + i * 7},{1000 + i * 137.5}\n" for i in range(30)])
    spec = tables.build_spec(path)
    assert spec["task"] == "number"
    assert 1000.0 <= spec["labelStats"]["min"] <= spec["labelStats"]["max"] <= 1000 + 29 * 137.5
    assert spec["labelStats"]["std"] > 0
    assert spec["labels"] == []
    # The scaled target for the average row is 0, and unscale puts it back.
    assert tables.label_target(str(spec["labelStats"]["mean"]), spec) == pytest.approx(0.0, abs=1e-6)
    assert tables.unscale_number(0.0, spec) == pytest.approx(spec["labelStats"]["mean"])


def test_numeric_answer_with_few_whole_numbers_stays_a_category(tmp_path):
    path = write_csv(tmp_path / "grades.csv", "hours,attended,grade\n",
                     [f"{i},{i % 5},{i % 3}\n" for i in range(24)])
    spec = tables.build_spec(path)
    assert spec["task"] == "category"
    assert spec["labels"] == ["0", "1", "2"]


def test_task_can_be_forced_even_when_it_looks_numeric(tmp_path):
    path = write_csv(tmp_path / "forced.csv", "a,b,score\n",
                     [f"{i},{i * 2},{i * 3.5}\n" for i in range(20)])
    assert tables.build_spec(path)["task"] == "number"
    assert tables.build_spec(path, task="category")["task"] == "category"


def test_number_scaling_is_fitted_on_training_rows_only(sales):
    spec = tables.build_spec(sales)
    age = next(c for c in spec["columns"] if c["name"] == "age")
    train_rows = []
    with open(sales, "rb") as handle:
        for offset in spec["trainOffsets"]:
            handle.seek(offset)
            train_rows.append(handle.readline().decode().strip().split(",")[0])
    expected = sum(float(v) for v in train_rows) / len(train_rows)
    assert age["mean"] == pytest.approx(expected)
    assert spec["statsFrom"] == "training rows only"
    # A value equal to the training average encodes to exactly 0.
    features, _, _ = tables.encode_row([str(expected), "Pune", "x", "1", "no"], spec)
    assert features[age["slot"]] == pytest.approx(0.0, abs=1e-6)


def test_blank_cells_encode_to_zero_and_are_counted(sales):
    spec = tables.build_spec(sales)
    features, missing, unknown = tables.encode_row(["", "", "", "", "no"], spec)
    assert features == [0.0] * spec["featureCount"]
    assert missing == 3  # age, city and spend are kept; notes is skipped as free text
    assert unknown == 0


def test_unknown_word_value_encodes_to_all_zero_flags(sales):
    spec = tables.build_spec(sales)
    city = next(c for c in spec["columns"] if c["name"] == "city")
    features, missing, unknown = tables.encode_row(["31", "Delhi", "x", "1", "no"], spec)
    assert features[city["slot"]:city["slot"] + 3] == [0.0, 0.0, 0.0]
    assert unknown == 1


def test_rows_with_the_wrong_width_are_skipped_and_reported(tmp_path):
    rows = SALES_ROWS + ["1,2,3\n", "99,Delhi,ok,5,yes,extra,cells\n"]
    path = write_csv(tmp_path / "ragged.csv", SALES_HEADER, rows)
    spec = tables.build_spec(path)
    assert spec["rows"]["skippedWidth"] == 2
    assert spec["rows"]["usable"] == 10
    assert any("did not match the header" in note for note in spec["notes"])


def test_only_the_first_max_rows_are_used(tmp_path, monkeypatch):
    monkeypatch.setattr(tables, "MAX_ROWS", 25)
    path = write_csv(tmp_path / "big.csv", "a,b,label\n",
                     [f"{i},{i * 2},{'x' if i % 2 else 'y'}\n" for i in range(60)])
    spec = tables.build_spec(path)
    assert spec["rows"]["usable"] == 25
    assert spec["rows"]["truncatedRows"] == 35
    assert any("Only the first" in note for note in spec["notes"])


def test_feature_width_cap_drops_the_widest_word_column(tmp_path, monkeypatch):
    monkeypatch.setattr(tables, "MAX_FEATURES", 6)
    header = "a,b,city,many,label\n"
    rows = [f"{i},{i * 2},{'c' + str(i % 3)},{'m' + str(i % 5)},{'x' if i % 2 else 'y'}\n"
            for i in range(30)]
    spec = tables.build_spec(write_csv(tmp_path / "wide.csv", header, rows))
    kinds = {c["name"]: c["kind"] for c in spec["columns"]}
    assert spec["featureCount"] <= 6
    assert kinds["many"] == "skipped" and "keep the model under" in next(
        c for c in spec["columns"] if c["name"] == "many")["reason"]


def test_spec_refuses_files_it_cannot_learn_from(tmp_path):
    with pytest.raises(tables.TableError, match="at least two columns"):
        tables.build_spec(write_csv(tmp_path / "one.csv", "only\n", ["1\n", "2\n"]))
    with pytest.raises(tables.TableError, match="empty"):
        tables.build_spec(write_csv(tmp_path / "empty.csv", "", []))
    with pytest.raises(tables.TableError, match="fewer than 2 usable rows"):
        tables.build_spec(write_csv(tmp_path / "short.csv", "a,label\n", ["1,x\n"]))
    with pytest.raises(tables.TableError, match="No column"):
        tables.build_spec(write_csv(tmp_path / "text.csv", "essay1,essay2,label\n",
                                    [f"a completely unique sentence number {i},another one {i},x\n" for i in range(12)]))
    with pytest.raises(tables.TableError, match="at least 2 different values"):
        tables.build_spec(write_csv(tmp_path / "onelabel.csv", "a,b,label\n",
                                    [f"{i},{i * 2},same\n" for i in range(12)]))
    with pytest.raises(tables.TableError, match="too many for a table model"):
        tables.build_spec(write_csv(tmp_path / "manyl.csv", "a,b,label\n",
                                    [f"{i},{i * 2},label-{i}\n" for i in range(120)]))


# ---------------------------------------------------------------------------
# Saving, loading and listing
# ---------------------------------------------------------------------------

def test_save_and_load_round_trip_drops_row_offsets(sales, table_root):
    spec = tables.build_spec(sales)
    path = tables.save_spec("sales", spec)
    assert os.path.isfile(path)
    with open(path, encoding="utf-8") as handle:
        stored = json.load(handle)
    assert "trainOffsets" not in stored and "testOffsets" not in stored
    assert stored["dataset"] == "sales"

    loaded = tables.load_spec("sales")
    assert loaded["labels"] == spec["labels"]
    assert loaded["featureCount"] == spec["featureCount"]
    assert loaded["columns"] == spec["columns"]
    assert tables.load_spec("sales")["task"] == "category"


def test_load_refuses_a_spec_from_another_version(sales, table_root):
    tables.save_spec("sales", tables.build_spec(sales))
    path = tables.spec_path("sales")
    with open(path, encoding="utf-8") as handle:
        stored = json.load(handle)
    stored["version"] = 99
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(stored, handle)
    with pytest.raises(tables.TableError, match="different CNNbuddy version"):
        tables.load_spec("sales")
    with pytest.raises(tables.TableError, match="No table model recipe"):
        tables.load_spec("missing")


def test_list_record_and_delete(sales, table_root):
    tables.save_spec("sales", tables.build_spec(sales))
    assert tables.has_weights("sales") is False
    with open(tables.weights_path("sales"), "wb") as handle:
        handle.write(b"not really weights")
    tables.record_result("sales", {"accuracy": 0.8, "epochs": 5})

    listed = tables.list_tables()
    assert len(listed) == 1
    assert listed[0]["name"] == "sales"
    assert listed[0]["hasWeights"] is True
    assert listed[0]["accuracy"] == 0.8
    assert listed[0]["label"] == "churned"

    assert tables.delete_table("sales") is True
    assert tables.list_tables() == []
    assert tables.delete_table("sales") is False


# ---------------------------------------------------------------------------
# Labelling a NEW spreadsheet
# ---------------------------------------------------------------------------

@pytest.fixture
def trained(sales):
    return tables.build_spec(sales)


def test_check_new_file_accepts_reordered_columns(tmp_path, trained):
    path = write_csv(tmp_path / "new.csv", "city,age,churned,spend,notes\n",
                     ["Pune,30,no,10,fine\n", "Nagpur,44,,20,x\n"])
    report = tables.check_new_file(path, trained)
    assert report["ok"] is True
    assert report["rows"] == 2
    assert report["missingColumns"] == []
    assert report["labelColumnPresent"] is True


def test_check_new_file_refuses_a_missing_needed_column(tmp_path, trained):
    path = write_csv(tmp_path / "new.csv", "age,notes,churned\n", ["30,fine,no\n"])
    report = tables.check_new_file(path, trained)
    assert report["ok"] is False
    assert sorted(report["missingColumns"]) == ["city", "spend"]
    assert "missing column" in report["problem"].lower()


def test_check_new_file_reports_extra_columns(tmp_path, trained):
    path = write_csv(tmp_path / "new.csv", "age,city,notes,spend,churned,invoice\n",
                     ["30,Pune,fine,10,no,INV-1\n"])
    report = tables.check_new_file(path, trained)
    assert report["ok"] is True
    assert report["extraColumns"] == ["invoice"]


def test_iter_new_rows_matches_columns_by_name_not_position(tmp_path, trained):
    path = write_csv(tmp_path / "new.csv", "city,notes,age,spend,churned\n",
                     ["Nagpur,fine,31,120.5,no\n", "Delhi,x,,5,yes\n"])
    rows = list(tables.iter_new_rows(path, trained))
    assert len(rows) == 2
    city = next(c for c in trained["columns"] if c["name"] == "city")
    assert rows[0]["features"][city["slot"]:city["slot"] + 3] == [0.0, 1.0, 0.0]
    assert rows[0]["problems"] == []
    assert rows[0]["actualLabel"] == "no"
    assert rows[1]["missing"] >= 1 and rows[1]["unknown"] == 1
    assert rows[1]["rowNumber"] == 2
    assert rows[1]["row"][0] == "Delhi"


def test_iter_new_rows_stops_at_the_row_cap(tmp_path, trained, monkeypatch):
    monkeypatch.setattr(tables, "MAX_PREDICT_ROWS", 3)
    path = write_csv(tmp_path / "many.csv", SALES_HEADER, SALES_ROWS)
    assert len(list(tables.iter_new_rows(path, trained))) == 3


def test_prediction_columns_match_the_task(sales, tmp_path):
    category = tables.build_spec(sales)
    assert tables.prediction_columns(category) == [
        "predicted_churned", "confidence_percent", "second_guess", "second_percent", "needs_review"]
    numeric = tables.build_spec(write_csv(tmp_path / "prices.csv", "rooms,area,price\n",
                                          [f"{i},{40 + i * 7},{1000 + i * 137.5}\n" for i in range(30)]))
    assert tables.prediction_columns(numeric) == [
        "predicted_price", "outside_training_range", "needs_review"]


def test_write_prediction_csv_keeps_original_columns_and_appends_answers(tmp_path, trained):
    source = write_csv(tmp_path / "new.csv", "age,city,notes,spend,churned\n",
                       ["31,Nagpur,fine,120.5,no\n", "45,Pune,broken,10,yes\n"])
    out = str(tmp_path / "out.csv")
    results = [
        {"row": ["31", "Nagpur", "fine", "120.5", "no"], "values": ["no", "82.5", "yes", "17.5", "no"], "needsReview": False},
        {"row": ["45", "Pune", "broken", "10", "yes"], "values": ["", "", "", "", "yes"], "needsReview": True, "predicted": ""},
    ]
    counts = tables.write_prediction_csv(out, trained, ["age", "city", "notes", "spend", "churned"], results)
    assert counts == {"rows": 2, "review": 1, "blank": 1}
    with open(out, "rb") as handle:
        raw = handle.read()
    assert raw.startswith(b"\xef\xbb\xbf")            # byte-order mark for Excel
    lines = raw.decode("utf-8-sig").splitlines()
    assert lines[0] == "age,city,notes,spend,churned,predicted_churned,confidence_percent,second_guess,second_percent,needs_review"
    assert lines[1] == "31,Nagpur,fine,120.5,no,no,82.5,yes,17.5,no"
    assert lines[2] == "45,Pune,broken,10,yes,,,,,yes"
    assert os.path.isfile(source)                       # the original is never touched


def test_prediction_writer_appends_answers_and_never_touches_the_original(tmp_path, trained):
    source = write_csv(tmp_path / "new.csv", "age,city,notes,spend,churned\n",
                       ["31,Nagpur,fine,120.5,no\n", "45,Pune,broken,10,yes\n"])
    before = open(source, encoding="utf-8").read()
    out = str(tmp_path / "out.csv")
    with tables.PredictionCsvWriter(out, trained, ["age", "city", "notes", "spend", "churned"]) as writer:
        writer.add({"row": ["31", "Nagpur", "fine", "120.5", "no"],
                    "values": ["no", "82.5", "yes", "17.5", "no"], "needsReview": False})
        writer.add({"row": ["45", "Pune", "broken", "10", "yes"],
                    "values": ["", "", "", "", "yes"], "needsReview": True})
        counts = writer.counts
    assert counts == {"rows": 2, "review": 1, "blank": 1}
    assert open(source, encoding="utf-8").read() == before          # original untouched
    assert not os.path.exists(out + ".tmp")                         # no leftovers
    lines = open(out, encoding="utf-8-sig").read().splitlines()
    assert lines[0].endswith("predicted_churned,confidence_percent,second_guess,second_percent,needs_review")
    assert len(lines) == 3


def test_prediction_writer_abort_leaves_no_file_behind(tmp_path, trained):
    out = str(tmp_path / "out.csv")
    writer = tables.PredictionCsvWriter(out, trained, ["age", "city", "notes", "spend", "churned"])
    writer.add({"row": ["1", "2", "3", "4", "5"], "values": ["no", "1", "", "", "no"]})
    writer.abort()
    assert not os.path.exists(out)
    assert not os.path.exists(out + ".tmp")


def test_totals_fold_rows_and_summarise_a_category_run(trained):
    totals = tables.new_totals()
    tables.add_to_totals(totals, {"predicted": "no", "confidence": 90.0, "needsReview": False, "actualLabel": "no"})
    tables.add_to_totals(totals, {"predicted": "yes", "confidence": 55.0, "needsReview": True, "actualLabel": "no"})
    tables.add_to_totals(totals, {"predicted": "", "confidence": None, "needsReview": True, "actualLabel": ""})
    summary = tables.summarise_table_run(trained, totals, threshold=70.0)
    assert summary["task"] == "category"
    assert summary["total"] == 3 and summary["predicted"] == 2 and summary["unreadable"] == 1
    assert summary["needsReview"] == 2
    assert summary["averageConfidencePercent"] == 72.5
    assert summary["perLabel"] == [{"label": "no", "count": 1}, {"label": "yes", "count": 1}]
    assert summary["agreementPercent"] == 50.0 and summary["agreementRows"] == 2
    assert "meanAbsoluteError" not in summary


def test_totals_summarise_a_number_run(tmp_path):
    spec = tables.build_spec(write_csv(tmp_path / "prices.csv", "rooms,area,price\n",
                                       [f"{i},{40 + i * 7},{1000 + i * 137.5}\n" for i in range(30)]))
    totals = tables.new_totals()
    tables.add_to_totals(totals, {"predicted": "yes", "predictedNumber": 1200.0, "needsReview": False,
                                  "outsideRange": False, "actualLabel": "1137.5"})
    tables.add_to_totals(totals, {"predicted": "yes", "predictedNumber": 5000.0, "needsReview": True,
                                  "outsideRange": True, "actualLabel": "not a number"})
    tables.add_to_totals(totals, {"predicted": "", "predictedNumber": None, "needsReview": True,
                                  "outsideRange": False, "actualLabel": ""})
    summary = tables.summarise_table_run(spec, totals)
    assert summary["task"] == "number"
    assert summary["total"] == 3 and summary["predicted"] == 2 and summary["unreadable"] == 1
    assert summary["smallest"] == 1200.0 and summary["largest"] == 5000.0
    assert summary["outsideTrainingRange"] == 1
    assert summary["meanAbsoluteError"] == 62.5 and summary["scoredRows"] == 1
    assert "perLabel" not in summary and "averageConfidencePercent" not in summary


def test_record_plan_round_trips_so_prediction_can_rebuild_the_model(sales, table_root):
    tables.save_spec("sales", tables.build_spec(sales))
    plan = {"task": "category", "width": 5, "outputs": 2, "fallback": True,
            "steps": [{"op": "linear", "in": 5, "out": 2}], "parameters": 12,
            "used": ["x"], "skipped": [], "removedSoftmax": False}
    tables.record_plan("sales", plan)
    assert tables.load_spec("sales")["plan"] == plan
    assert tables.load_spec("sales")["labels"] == ["no", "yes"]     # recipe still intact
    tables.record_plan("missing-dataset", plan)                     # no crash, no file created
    assert not os.path.isfile(tables.spec_path("missing-dataset"))


def test_label_target_and_decode_round_trip(trained):
    assert tables.label_target("yes", trained) == float(trained["labels"].index("yes"))
    assert tables.label_target("", trained) is None
    assert tables.label_target("maybe", trained) is None
    assert tables.decode_label(0, trained) == "no"
    assert tables.decode_label(99, trained) == ""


def test_iter_new_rows_honours_an_explicit_row_cap(tmp_path, trained):
    path = write_csv(tmp_path / "cap.csv", SALES_HEADER, SALES_ROWS)
    assert len(list(tables.iter_new_rows(path, trained, max_rows=2))) == 2
    assert len(list(tables.iter_new_rows(path, trained, max_rows=0))) == 1   # clamped up, never unbounded
    assert len(list(tables.iter_new_rows(path, trained))) == 10              # default cap leaves a small file alone
