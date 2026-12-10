"""Table (spreadsheet) models — learn from CSV columns, then label new rows.

Plain English: you upload a spreadsheet, CNNbuddy works out which columns are
numbers and which are short repeated words, turns them into a form a small
network can learn from, and trains it to predict either

  * a **category** ("is this a complaint?", "which city?") — the label column
    holds words or a handful of distinct numbers, or
  * a **number** ("how much will this cost?", "how many days?") — the label
    column holds many different numbers.

Then 🔎 Use my model can read a *new* spreadsheet with the same columns and add
its answers to it, row by row, without anything leaving this computer.

Honest scope — please keep these limits visible in the UI and docs:

* Every row must fit on **one line** of the file (a cell containing a line break
  breaks the row index). Quoted commas are fine.
* Numbers must be plain-ish: ``1234.5``, ``$1,234.50`` and ``12%`` are
  understood; ``1.234,56`` (European ordering) is not and is treated as text.
* A column with long free text is **skipped**, not understood. There is no
  language model here — word columns only work when they repeat (a city, a
  colour, a status).
* Feature scaling and the label vocabulary are fitted on the **training rows
  only**, so the test score is not inflated by peeking.
* The model finds **correlations in the rows you gave it**. It cannot find
  causes, and it is only as good as the spreadsheet it learned from.
* This module is deliberately **PyTorch-free** so all of its limits, encoding
  and reporting can be unit-tested on any machine.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .paths import data_path

TABLE_ROOT = data_path("tables")
SPEC_VERSION = 1

MAX_FILE_BYTES = 64 * 1024 * 1024     # matches the CSV upload cap in main.py
MAX_ROWS = 100_000                    # rows read while building a model spec
MAX_COLUMNS = 200
MAX_FEATURES = 512                    # encoded width — keeps table models small
MAX_CATEGORIES = 40                   # most distinct values a word column may have
NUMBER_RATIO = 0.8                    # share of filled cells that must parse as numbers
MIN_ROWS = 2                          # hard floor (matches the previous behaviour)
REVIEW_ROWS = 50                      # below this, warn that scores will be noisy
MAX_PREDICT_ROWS = 200_000            # rows labelled in one prediction job

_SLUG = re.compile(r"[^\w\u0300-\u036F\u0900-\u097F-]+", re.UNICODE)  # any script's letters/digits/marks
_CURRENCY = "$€£₹¥₽₩"
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")


class TableError(ValueError):
    """A spreadsheet problem we can explain in one plain sentence."""


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------

def safe_name(name: str) -> str:
    """Filesystem-safe dataset name (same rules as datasets.safe_slug)."""
    slug = slugify(name)
    if not slug:
        raise TableError("That spreadsheet name has no usable letters or numbers in it.")
    if len(slug) > 80:
        slug = slug[:80].rstrip("_")
    return slug


def slugify(name: str) -> str:
    """NFC-normalised filesystem-safe slug ("" when nothing usable remains).

    One definition shared with datasets.safe_slug, so a name means the same
    thing wherever it is used. Keeps letters, digits and combining marks of
    any script (Devanagari matras are marks, not word characters).
    """
    import unicodedata
    slug = _SLUG.sub("_", unicodedata.normalize("NFC", str(name or "")).strip()).strip("_")
    return slug if any(ch.isalnum() for ch in slug) else ""


def to_number(text: Any) -> Optional[float]:
    """Best-effort plain number parse. Returns None for blank or non-numeric text.

    Understands ``12``, ``-3.5``, ``$1,234.50``, ``12 %``. Deliberately does not
    guess at ambiguous formats such as ``1.234,56``.
    """
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    s = s.strip(_CURRENCY).strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    s = s.replace(" ", "")
    if not s:
        return None
    if _THOUSANDS.match(s):
        s = s.replace(",", "")
    try:
        value = float(s)
    except ValueError:
        return None
    if value != value or value in (float("inf"), float("-inf")):  # NaN / inf
        return None
    return value


def _clean(text: Any) -> str:
    return str("" if text is None else text).strip()


def spec_path(name: str) -> str:
    return os.path.join(TABLE_ROOT, f"{safe_name(name)}.json")


def weights_path(name: str) -> str:
    return os.path.join(TABLE_ROOT, f"{safe_name(name)}.pt")


def spec_exists(name: str) -> bool:
    return os.path.isfile(spec_path(name))


def has_weights(name: str) -> bool:
    return os.path.isfile(weights_path(name))


# ---------------------------------------------------------------------------
# Reading a spreadsheet
# ---------------------------------------------------------------------------

def _open(path: str):
    if not os.path.isfile(path):
        raise TableError(f"Spreadsheet not found: {os.path.basename(path)}")
    if os.path.getsize(path) > MAX_FILE_BYTES:
        raise TableError("That spreadsheet is bigger than 64 MB — please trim it first.")
    return open(path, "rb")


def _read_row(handle, offset: int) -> Optional[List[str]]:
    handle.seek(offset)
    raw = handle.readline()
    if not raw:
        return None
    try:
        return next(csv.reader([raw.decode("utf-8", errors="replace").rstrip("\r\n")]))
    except (csv.Error, StopIteration):
        return None


def read_header(path: str) -> List[str]:
    with _open(path) as handle:
        line = handle.readline()
        if not line.strip():
            raise TableError("The file is empty — a spreadsheet needs a header row of column names.")
        try:
            header = next(csv.reader([line.decode("utf-8", errors="replace").rstrip("\r\n")]))
        except (csv.Error, StopIteration) as exc:
            raise TableError(f"Could not read the header row: {exc}")
    header = [_clean(h) for h in header]
    if len(header) < 2:
        raise TableError("A spreadsheet needs at least two columns: something to learn from, and the answer.")
    if len(header) > MAX_COLUMNS:
        raise TableError(f"That file has {len(header)} columns — the limit is {MAX_COLUMNS}.")
    if not any(header):
        raise TableError("The header row has no column names in it.")
    return header


def _index_rows(path: str, header: List[str], max_rows: Optional[int] = None) -> Tuple[List[int], Dict[str, int]]:
    """One streaming pass: byte offsets of well-shaped rows plus skip counters."""
    width = len(header)
    limit = MAX_ROWS if max_rows is None else max(1, int(max_rows))
    offsets: List[int] = []
    counters = {"skippedWidth": 0, "skippedBlank": 0, "truncatedRows": 0, "total": 0}
    with _open(path) as handle:
        handle.readline()  # header
        while True:
            offset = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            counters["total"] += 1
            if len(offsets) >= limit:
                counters["truncatedRows"] += 1
                continue
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not text.strip():
                counters["skippedBlank"] += 1
                continue
            try:
                row = next(csv.reader([text]))
            except (csv.Error, StopIteration):
                counters["skippedWidth"] += 1
                continue
            if len(row) != width:
                counters["skippedWidth"] += 1
                continue
            offsets.append(offset)
    return offsets, counters


def split_offsets(offsets: Sequence[int], seed: int = 42, test_share: float = 0.2) -> Tuple[List[int], List[int]]:
    """Deterministic 80/20 split — same recipe the image and CSV loaders use."""
    order = list(range(len(offsets)))
    random.Random(seed).shuffle(order)
    n_test = max(1, int(round(test_share * len(order)))) if len(order) >= 2 else 0
    n_test = min(n_test, max(0, len(order) - 1))
    test = [offsets[i] for i in order[:n_test]]
    train = [offsets[i] for i in order[n_test:]]
    return train, test


# ---------------------------------------------------------------------------
# Column profiling
# ---------------------------------------------------------------------------

def _profile_columns(path: str, header: List[str], offsets: Sequence[int], label_index: int) -> List[Dict[str, Any]]:
    """Column kinds and rough stats from the usable rows (first pass)."""
    width = len(header)
    cols: List[Dict[str, Any]] = []
    for index, name in enumerate(header):
        cols.append({
            "name": name or f"column {index + 1}",
            "index": index,
            "filled": 0, "blank": 0, "numeric": 0,
            "sum": 0.0, "sumsq": 0.0, "min": None, "max": None,
            "values": {}, "valueOverflow": False,
        })
    with _open(path) as handle:
        for offset in offsets:
            row = _read_row(handle, offset)
            if row is None or len(row) != width:
                continue
            for index in range(width):
                if index == label_index:
                    continue
                cell = _clean(row[index])
                col = cols[index]
                if not cell:
                    col["blank"] += 1
                    continue
                col["filled"] += 1
                value = to_number(cell)
                if value is None:
                    if not col["valueOverflow"]:
                        if len(col["values"]) < MAX_CATEGORIES:
                            col["values"][cell] = col["values"].get(cell, 0) + 1
                        else:
                            col["valueOverflow"] = True
                            col["values"] = {}
                    continue
                col["numeric"] += 1
                col["sum"] += value
                col["sumsq"] += value * value
                col["min"] = value if col["min"] is None else min(col["min"], value)
                col["max"] = value if col["max"] is None else max(col["max"], value)
    return cols


def _classify_column(col: Dict[str, Any]) -> Tuple[str, str]:
    """Return (kind, reason) for one profiled column."""
    filled = col["filled"]
    if filled == 0:
        return "skipped", "empty in every row — nothing to learn from"
    numeric_share = col["numeric"] / filled if filled else 0.0
    distinct_text = len(col["values"])
    if numeric_share >= NUMBER_RATIO and col["numeric"] > 0:
        return "number", ""
    if col["valueOverflow"]:
        return "skipped", f"more than {MAX_CATEGORIES} different values — that looks like free text, not a category"
    if distinct_text <= 1:
        return "skipped", "only one value in the whole column — nothing to learn from"
    if distinct_text <= MAX_CATEGORIES and numeric_share < 0.2 and distinct_text * 2 <= filled:
        return "category", ""
    if distinct_text * 2 > filled:
        return "skipped", (f"its values hardly repeat ({distinct_text} different values in {filled} rows) — "
                           "that looks like free text, not a category")
    return "skipped", "mixed words and numbers with no clear pattern"


def _fit_number_stats(path: str, cols: List[Dict[str, Any]], offsets: Sequence[int]) -> None:
    """Recompute number-column stats on the training rows only (second pass)."""
    targets = [c for c in cols if c.get("kind") == "number"]
    if not targets:
        return
    for col in targets:
        col.update(count=0, sum=0.0, sumsq=0.0, min=None, max=None, blank=0)
    with _open(path) as handle:
        for offset in offsets:
            row = _read_row(handle, offset)
            if row is None:
                continue
            for col in targets:
                cell = _clean(row[col["index"]]) if col["index"] < len(row) else ""
                value = to_number(cell)
                if value is None:
                    col["blank"] += 1
                    continue
                col["count"] += 1
                col["sum"] += value
                col["sumsq"] += value * value
                col["min"] = value if col["min"] is None else min(col["min"], value)
                col["max"] = value if col["max"] is None else max(col["max"], value)
    for col in targets:
        count = max(1, int(col.get("count") or 0))
        mean = col["sum"] / count
        variance = max(0.0, col["sumsq"] / count - mean * mean)
        col["mean"] = mean
        col["std"] = variance ** 0.5 or 1.0
        col["filled"] = int(col.get("count") or 0)


def _fit_label(path: str, offsets: Sequence[int], label_index: int, task: str) -> Dict[str, Any]:
    """Label vocabulary (category) or label scaling (number) from training rows."""
    values: List[str] = []
    with _open(path) as handle:
        for offset in offsets:
            row = _read_row(handle, offset)
            if row is None or label_index >= len(row):
                continue
            values.append(_clean(row[label_index]))
    if task == "number":
        numbers = [v for v in (to_number(x) for x in values) if v is not None]
        if len(numbers) < MIN_ROWS:
            raise TableError("The answer column has fewer than 2 usable numbers, so there is nothing to learn.")
        mean = sum(numbers) / len(numbers)
        variance = sum((n - mean) ** 2 for n in numbers) / len(numbers)
        return {
            "labels": [],
            "stats": {"mean": mean, "std": variance ** 0.5 or 1.0,
                      "min": min(numbers), "max": max(numbers), "count": len(numbers)},
            "unusable": len(values) - len(numbers),
        }
    counts: Dict[str, int] = {}
    for value in values:
        if value:
            counts[value] = counts.get(value, 0) + 1
    if len(counts) < 2:
        raise TableError("The answer column needs at least 2 different values — a model cannot learn from one answer only.")
    labels = sorted(counts)
    if len(labels) > MAX_CATEGORIES * 2:
        raise TableError(f"The answer column has {len(labels)} different values — that is too many for a table model (limit {MAX_CATEGORIES * 2}). Group some together and try again.")
    return {"labels": labels, "stats": None, "unusable": len(values) - sum(counts.values()), "counts": counts}


def _filter_usable_labels(path: str, train_offsets: Sequence[int], test_offsets: Sequence[int],
                          label_index: int, probe: Dict[str, Any]) -> Tuple[List[int], List[int], int, int]:
    """Drop rows whose answer cannot become a training target (third pass)."""
    kept: Tuple[List[int], List[int]] = ([], [])
    dropped = [0, 0]
    with _open(path) as handle:
        for group, offsets in enumerate((train_offsets, test_offsets)):
            for offset in offsets:
                row = _read_row(handle, offset)
                cell = row[label_index] if row is not None and label_index < len(row) else ""
                if label_target(cell, probe) is None:
                    dropped[group] += 1
                else:
                    kept[group].append(offset)
    return kept[0], kept[1], dropped[0], dropped[1]


def _detect_task(path: str, offsets: Sequence[int], label_index: int, forced: str = "auto") -> Tuple[str, str]:
    """Decide category vs number from the label column. Returns (task, why)."""
    if forced in ("category", "number"):
        return forced, "you chose it"
    sample: List[str] = []
    with _open(path) as handle:
        for offset in offsets[:5000]:
            row = _read_row(handle, offset)
            if row is not None and label_index < len(row):
                sample.append(_clean(row[label_index]))
    filled = [s for s in sample if s]
    if not filled:
        raise TableError("The answer column is empty — pick a column that holds the answer you want.")
    numbers = [to_number(s) for s in filled]
    numeric = [n for n in numbers if n is not None]
    if len(numeric) / len(filled) >= NUMBER_RATIO:
        distinct = len(set(numeric))
        all_integers = all(float(n).is_integer() for n in numeric)
        if distinct <= 8 and all_integers:
            return "category", f"only {distinct} different whole numbers, so they are treated as named groups"
        return "number", f"{distinct} different numbers, so it is treated as a value to estimate"
    return "category", "the answers are words, so they are treated as named groups"


# ---------------------------------------------------------------------------
# Spec building / storage
# ---------------------------------------------------------------------------

def build_spec(path: str, label: Optional[str] = None, task: str = "auto", seed: int = 42,
               max_rows: Optional[int] = None) -> Dict[str, Any]:
    """Read a spreadsheet and work out exactly how to turn its rows into numbers.

    Nothing here trains a model — it produces the recipe (the *spec*) that both
    training and later prediction follow, so a new file is encoded the same way.
    """
    header = read_header(path)
    label_index = _resolve_label_column(header, label)
    limit = MAX_ROWS if max_rows is None else max(1, int(max_rows))
    offsets, counters = _index_rows(path, header, limit)
    if len(offsets) < MIN_ROWS:
        raise TableError("That spreadsheet has fewer than 2 usable rows. Every row must fit on one line, and match the header's column count.")

    task, why = _detect_task(path, offsets, label_index, task)
    cols = _profile_columns(path, header, offsets, label_index)
    for col in cols:
        kind, reason = _classify_column(col)
        col["kind"], col["reason"] = kind, reason

    usable = [c for c in cols if c["kind"] != "skipped"]
    if not usable:
        raise TableError("No column in that file could be used: CNNbuddy needs numbers or short repeated words. Long text columns are skipped.")
    _drop_to_fit(usable, cols)

    train_offsets, test_offsets = split_offsets(offsets, seed=seed)
    if not train_offsets:
        raise TableError("Not enough rows to hold any back for testing — add more rows (20+ is a sensible minimum).")
    _fit_number_stats(path, cols, train_offsets)
    label_fit = _fit_label(path, train_offsets, label_index, task)

    # Third pass: drop rows whose answer the model was never taught (a blank
    # answer, a number that will not parse, or a word that only appears in the
    # held-back rows). Silently training on them would produce nonsense.
    probe = {"task": task, "labels": label_fit["labels"], "labelStats": label_fit["stats"],
             "labelColumn": {"name": header[label_index], "index": label_index}}
    train_offsets, test_offsets, dropped_train, dropped_test = _filter_usable_labels(
        path, train_offsets, test_offsets, label_index, probe)
    if len(train_offsets) < MIN_ROWS:
        raise TableError("After removing rows with an unusable answer, fewer than 2 training rows are left.")
    label_fit["unusable"] = dropped_train
    label_fit["unseenTest"] = dropped_test

    slot = 0
    for col in cols:
        if col["kind"] == "number":
            col["slot"], col["width"] = slot, 1
            slot += 1
        elif col["kind"] == "category":
            vocab = sorted(col["values"]) or ["(blank)"]
            col["vocab"] = vocab
            col["slot"], col["width"] = slot, len(vocab)
            slot += len(vocab)
        else:
            col["slot"], col["width"] = None, 0
        for key in ("values", "sum", "sumsq", "valueOverflow", "numeric"):
            col.pop(key, None)
        col.pop("count", None)

    spec: Dict[str, Any] = {
        "version": SPEC_VERSION,
        "createdAt": int(time.time()),
        "sourceFile": os.path.basename(path),
        "task": task,
        "taskWhy": why,
        "header": header,
        "labelColumn": {"name": header[label_index], "index": label_index},
        "labels": label_fit["labels"],
        "labelCounts": label_fit.get("counts", {}),
        "labelStats": label_fit["stats"],
        "columns": cols,
        "featureCount": slot,
        "rows": {
            "total": counters["total"],
            "usable": len(offsets),
            "skippedWidth": counters["skippedWidth"],
            "skippedBlank": counters["skippedBlank"],
            "truncatedRows": counters["truncatedRows"],
            "rowLimit": limit,
            "train": len(train_offsets),
            "test": len(test_offsets),
            "unusableLabel": label_fit.get("unusable", 0),
            "unseenTestLabel": label_fit.get("unseenTest", 0),
        },
        "trainOffsets": train_offsets,
        "testOffsets": test_offsets,
        "splitSeed": seed,
        "statsFrom": "training rows only",
        "notes": [],
    }
    spec["notes"] = explain_spec(spec)
    return spec


def _resolve_label_column(header: Sequence[str], label: Optional[str]) -> int:
    """Pick the answer column: by name, by 1-based position, or the last one."""
    if label is None or _clean(label) == "":
        return len(header) - 1
    wanted = _clean(label)
    for index, name in enumerate(header):
        if name == wanted:
            return index
    lowered = wanted.lower()
    for index, name in enumerate(header):
        if name.lower() == lowered:
            return index
    if wanted.lstrip("-").isdigit():
        position = int(wanted)
        if 1 <= position <= len(header):
            return position - 1
    raise TableError(f"There is no column called '{wanted}'. Columns found: {', '.join(header[:12])}"
                     + ("…" if len(header) > 12 else ""))


def _drop_to_fit(usable: List[Dict[str, Any]], cols: List[Dict[str, Any]]) -> None:
    """Keep the encoded width under MAX_FEATURES, widest word columns first out."""
    def width(col: Dict[str, Any]) -> int:
        if col["kind"] == "number":
            return 1
        return min(len(col["values"]), MAX_CATEGORIES)

    total = sum(width(c) for c in usable)
    if total <= MAX_FEATURES:
        return
    for col in sorted([c for c in usable if c["kind"] == "category"], key=width, reverse=True):
        if total <= MAX_FEATURES:
            break
        total -= width(col)
        col["kind"] = "skipped"
        col["reason"] = f"dropped to keep the model under {MAX_FEATURES} numbers per row"


def explain_spec(spec: Dict[str, Any]) -> List[str]:
    """Plain-English notes about what CNNbuddy will actually learn from."""
    notes: List[str] = []
    rows = spec["rows"]
    kept = [c for c in spec["columns"] if c["kind"] != "skipped"]
    numbers = [c["name"] for c in kept if c["kind"] == "number"]
    words = [c for c in kept if c["kind"] == "category"]
    skipped = [c for c in spec["columns"] if c["kind"] == "skipped"]

    if spec["task"] == "number":
        notes.append(f"Learning to estimate a number: '{spec['labelColumn']['name']}' "
                     f"(seen from {spec['labelStats']['min']:g} to {spec['labelStats']['max']:g} in training).")
    else:
        notes.append(f"Learning to pick one of {len(spec['labels'])} answers for "
                     f"'{spec['labelColumn']['name']}': {', '.join(spec['labels'][:8])}"
                     + ("…" if len(spec["labels"]) > 8 else "") + ".")
    if numbers:
        notes.append(f"Number columns used as-is: {', '.join(numbers[:10])}"
                     + ("…" if len(numbers) > 10 else "") + ".")
    for col in words[:6]:
        notes.append(f"'{col['name']}' is words, so it became {col['width']} yes/no flags "
                     f"({', '.join(col['vocab'][:5])}{'…' if col['width'] > 5 else ''}).")
    if len(words) > 6:
        notes.append(f"…and {len(words) - 6} more word columns were turned into flags the same way.")
    for col in skipped[:4]:
        notes.append(f"'{col['name']}' was skipped — {col.get('reason') or 'not usable'}.")
    if len(skipped) > 4:
        notes.append(f"…and {len(skipped) - 4} more columns were skipped.")

    blanks = sum(int(c.get("blank") or 0) for c in kept)
    if blanks:
        notes.append(f"{blanks} empty cell(s) were filled with the column average — a guess, not real data.")
    if rows["skippedWidth"]:
        notes.append(f"{rows['skippedWidth']} row(s) were skipped because they did not match the header's column count "
                     "(a cell containing a line break causes this).")
    if rows["truncatedRows"]:
        notes.append(f"Only the first {rows['rowLimit']:,} rows were used; {rows['truncatedRows']:,} more were left out.")
    if rows["unusableLabel"]:
        notes.append(f"{rows['unusableLabel']} training row(s) had an unusable answer "
                     "(empty, or not a number when a number was expected) and were ignored.")
    if rows.get("unseenTestLabel"):
        if spec["task"] == "category":
            notes.append(f"{rows['unseenTestLabel']} held-back row(s) had an answer never seen in training "
                         "and were left out of the score.")
        else:
            notes.append(f"{rows['unseenTestLabel']} held-back row(s) had an unusable answer and were left out of the score.")
    if rows["train"] < REVIEW_ROWS:
        notes.append(f"Only {rows['train']} training rows — the score will be noisy. 200+ rows trains much more reliably.")
    notes.append(f"Each row becomes {spec['featureCount']} number(s); scaling was fitted on the {rows['train']} training rows only.")
    return notes


def save_spec(name: str, spec: Dict[str, Any]) -> str:
    """Store the recipe next to the weights. Offsets are dropped — they only
    make sense for the exact file they were read from."""
    os.makedirs(TABLE_ROOT, exist_ok=True)
    stored = {k: v for k, v in spec.items() if k not in ("trainOffsets", "testOffsets")}
    stored["dataset"] = safe_name(name)
    path = spec_path(name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(stored, handle, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def load_spec(name: str) -> Dict[str, Any]:
    path = spec_path(name)
    if not os.path.isfile(path):
        raise TableError(f"No table model recipe found for '{name}' — train it once first.")
    with open(path, encoding="utf-8") as handle:
        spec = json.load(handle)
    if int(spec.get("version") or 0) != SPEC_VERSION:
        raise TableError("That table model was made by a different CNNbuddy version — train it again.")
    return spec


def list_tables() -> List[Dict[str, Any]]:
    """Saved table models, newest first, for the UI list."""
    out: List[Dict[str, Any]] = []
    if not os.path.isdir(TABLE_ROOT):
        return out
    for filename in sorted(os.listdir(TABLE_ROOT)):
        if not filename.endswith(".json"):
            continue
        name = filename[:-5]
        try:
            spec = load_spec(name)
        except Exception:
            continue
        out.append({
            "name": name,
            "task": spec.get("task"),
            "label": (spec.get("labelColumn") or {}).get("name"),
            "labels": spec.get("labels") or [],
            "featureCount": spec.get("featureCount"),
            "rows": spec.get("rows") or {},
            "createdAt": spec.get("createdAt"),
            "hasWeights": has_weights(name),
            "accuracy": spec.get("result", {}).get("accuracy"),
            "meanAbsoluteError": spec.get("result", {}).get("meanAbsoluteError"),
        })
    out.sort(key=lambda item: item.get("createdAt") or 0, reverse=True)
    return out


def delete_table(name: str) -> bool:
    removed = False
    for path in (spec_path(name), weights_path(name)):
        if os.path.isfile(path):
            try:
                os.remove(path)
                removed = True
            except OSError:
                pass
    return removed


def record_result(name: str, result: Dict[str, Any]) -> None:
    """Store the score of a training run beside the recipe (for reports/UI)."""
    try:
        spec = load_spec(name)
    except TableError:
        return
    spec["result"] = result
    spec["resultAt"] = int(time.time())
    save_spec(name, spec)


# ---------------------------------------------------------------------------
# Encoding rows (training and prediction share this — that is the point)
# ---------------------------------------------------------------------------

def _kept_columns(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [c for c in spec["columns"] if c.get("kind") in ("number", "category") and c.get("slot") is not None]


def encode_row(row: Sequence[str], spec: Dict[str, Any]) -> Tuple[List[float], int, int]:
    """Turn one raw CSV row into the model's input numbers.

    Returns (features, missing_cells, unknown_word_values). Blanks become the
    column average (0 after scaling) and an unknown word becomes all-zero flags:
    both are honest "I don't know" signals, and the caller reports the counts.
    """
    features = [0.0] * int(spec.get("featureCount") or 0)
    missing = unknown = 0
    for col in _kept_columns(spec):
        index = int(col["index"])
        cell = _clean(row[index]) if index < len(row) else ""
        slot = int(col["slot"])
        if col["kind"] == "number":
            value = to_number(cell)
            if value is None:
                missing += 1
                continue
            features[slot] = (value - float(col.get("mean") or 0.0)) / float(col.get("std") or 1.0)
        else:
            if not cell:
                missing += 1
                continue
            vocab = col.get("vocab") or []
            if cell in vocab:
                features[slot + vocab.index(cell)] = 1.0
            else:
                unknown += 1
    return features, missing, unknown


def label_target(cell: Any, spec: Dict[str, Any]) -> Optional[float]:
    """The training target for one answer cell: class index, or scaled number."""
    text = _clean(cell)
    if not text:
        return None
    if spec.get("task") == "number":
        value = to_number(text)
        if value is None:
            return None
        stats = spec.get("labelStats") or {}
        return (value - float(stats.get("mean") or 0.0)) / float(stats.get("std") or 1.0)
    labels = spec.get("labels") or []
    if text not in labels:
        return None
    return float(labels.index(text))


def unscale_number(value: float, spec: Dict[str, Any]) -> float:
    """Back from the model's scaled number to the spreadsheet's own units."""
    stats = spec.get("labelStats") or {}
    return float(value) * float(stats.get("std") or 1.0) + float(stats.get("mean") or 0.0)


def decode_label(index: int, spec: Dict[str, Any]) -> str:
    labels = spec.get("labels") or []
    if 0 <= int(index) < len(labels):
        return labels[int(index)]
    return ""


# ---------------------------------------------------------------------------
# Checking and labelling a NEW spreadsheet
# ---------------------------------------------------------------------------

def check_new_file(path: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Does this new spreadsheet match what the model learned from?

    Refuses loudly when a column it needs is missing, because guessing from a
    shifted column would produce confident nonsense.
    """
    header = read_header(path)
    positions = {name.lower(): index for index, name in enumerate(header)}
    needed = _kept_columns(spec)
    missing = [c["name"] for c in needed if c["name"].lower() not in positions]
    extra = [name for name in header if name.lower() not in {c["name"].lower() for c in spec["columns"]}]
    label_present = spec["labelColumn"]["name"].lower() in positions
    offsets, counters = _index_rows(path, header)
    report = {
        "ok": not missing and len(offsets) >= 1,
        "rows": len(offsets),
        "truncatedRows": counters["truncatedRows"],
        "skippedWidth": counters["skippedWidth"],
        "missingColumns": missing,
        "extraColumns": extra[:10],
        "labelColumnPresent": label_present,
        "offsets": offsets[:MAX_PREDICT_ROWS],
    }
    if missing:
        report["problem"] = ("This file is missing column(s) the model learned from: "
                             + ", ".join(missing[:8])
                             + ". Add them (any order is fine — they are matched by name) or use the file you trained on.")
    elif not offsets:
        report["problem"] = "No usable rows found — every row must fit on one line and match the header's column count."
    return report


def map_columns(header: Sequence[str], spec: Dict[str, Any]) -> List[int]:
    """Column index in the new file for each spec column, or -1 when absent."""
    positions = {str(name).lower(): index for index, name in enumerate(header)}
    return [positions.get(str(col["name"]).lower(), -1) for col in spec["columns"]]


def reorder_row(row: Sequence[str], mapping: Sequence[int]) -> List[str]:
    """Put a new file's cells into the training file's column order."""
    out: List[str] = []
    for index in mapping:
        out.append(_clean(row[index]) if 0 <= index < len(row) else "")
    return out


def iter_new_rows(path: str, spec: Dict[str, Any], max_rows: Optional[int] = None) -> Iterator[Dict[str, Any]]:
    """Stream a new spreadsheet, encoded the same way the model was trained.

    Yields one dict per row: ``row`` (original cells, in the new file's order),
    ``features``, ``missing``, ``unknown``, ``problems`` (plain-English list).
    Stops after ``max_rows`` rows (default MAX_PREDICT_ROWS) so a huge file cannot
    run away — the caller reports what was left out.
    """
    limit = MAX_PREDICT_ROWS if max_rows is None else max(1, int(max_rows))
    header = read_header(path)
    mapping = map_columns(header, spec)
    label_index_new = next((i for i, name in enumerate(header)
                            if str(name).lower() == str(spec["labelColumn"]["name"]).lower()), -1)
    with _open(path) as handle:
        handle.readline()
        seen = 0
        while True:
            offset = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            if seen >= limit:
                break
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not text.strip():
                continue
            try:
                cells = next(csv.reader([text]))
            except (csv.Error, StopIteration):
                continue
            if len(cells) != len(header):
                continue
            seen += 1
            ordered = reorder_row(cells, mapping)
            features, missing, unknown = encode_row(ordered, spec)
            problems: List[str] = []
            if missing:
                problems.append(f"{missing} empty cell(s)")
            if unknown:
                problems.append(f"{unknown} word value(s) it has never seen")
            yield {
                "rowNumber": seen,
                "row": cells,
                "features": features,
                "missing": missing,
                "unknown": unknown,
                "problems": problems,
                "actualLabel": _clean(cells[label_index_new]) if label_index_new >= 0 else "",
            }


def prediction_columns(spec: Dict[str, Any]) -> List[str]:
    """Extra columns CNNbuddy adds to the user's spreadsheet."""
    label = str(spec["labelColumn"]["name"] or "answer")
    if spec.get("task") == "number":
        return [f"predicted_{label}", "outside_training_range", "needs_review"]
    return [f"predicted_{label}", "confidence_percent", "second_guess", "second_percent", "needs_review"]


def write_prediction_csv(out_path: str, spec: Dict[str, Any], header: Sequence[str],
                         results: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """Copy the user's rows and append CNNbuddy's answers.

    Never edits the original file — it writes a new one, which is the whole
    point of "copy, don't move".
    """
    extra = prediction_columns(spec)
    counts = {"rows": 0, "review": 0, "blank": 0}
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([str(h) for h in header] + extra)
        for item in results:
            row = [str(c) for c in item.get("row") or []]
            row += [str(v) if v is not None else "" for v in item.get("values") or []]
            writer.writerow(row)
            counts["rows"] += 1
            if item.get("needsReview"):
                counts["review"] += 1
            if not (item.get("values") or [""])[0]:
                counts["blank"] += 1
    os.replace(tmp, out_path)
    return counts


class PredictionCsvWriter:
    """Write a copy of the user's spreadsheet with CNNbuddy's answers appended.

    Row by row, so a long job can report progress while it writes, and so the
    whole file never has to sit in memory. The user's original file is only ever
    read — the answers go to a new file, and a failed run leaves no half-written
    result behind (the temporary file is removed).
    """

    def __init__(self, out_path: str, spec: Dict[str, Any], header: Sequence[str]):
        self.out_path = out_path
        self.extra = prediction_columns(spec)
        self.counts = {"rows": 0, "review": 0, "blank": 0}
        self._tmp = f"{out_path}.tmp"
        self._closed = False
        self._handle = open(self._tmp, "w", encoding="utf-8-sig", newline="")
        self._writer = csv.writer(self._handle)
        self._writer.writerow([str(h) for h in header] + self.extra)

    def add(self, record: Dict[str, Any]) -> None:
        if self._closed:
            raise TableError("That spreadsheet has already been finished — start a new run.")
        row = [str(c) for c in record.get("row") or []]
        row += ["" if v is None else str(v) for v in record.get("values") or []]
        self._writer.writerow(row)
        self.counts["rows"] += 1
        if record.get("needsReview"):
            self.counts["review"] += 1
        if not (record.get("values") or [""])[0]:
            self.counts["blank"] += 1

    def close(self) -> Dict[str, int]:
        if self._closed:
            return self.counts
        self._closed = True
        self._handle.flush()
        self._handle.close()
        os.replace(self._tmp, self.out_path)
        return self.counts

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._handle.close()
        finally:
            if os.path.exists(self._tmp):
                os.unlink(self._tmp)

    def __enter__(self) -> "PredictionCsvWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


def write_prediction_csv(out_path: str, spec: Dict[str, Any], header: Sequence[str],
                         results: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """One-shot version of PredictionCsvWriter (used by tests and small runs)."""
    with PredictionCsvWriter(out_path, spec, header) as writer:
        for record in results:
            writer.add(record)
    return writer.counts


# ---------------------------------------------------------------------------
# Totals for a labelling run — accumulated row by row so nothing has to be held
# in memory, then turned into the plain-English summary the screen shows.
# ---------------------------------------------------------------------------

def new_totals() -> Dict[str, Any]:
    return {
        "rows": 0, "review": 0, "blank": 0,
        "perLabel": {}, "confidenceSum": 0.0, "confidenceCount": 0,
        "agreementCorrect": 0, "agreementRows": 0,
        "errorSum": 0.0, "errorCount": 0, "outside": 0,
        "smallest": None, "largest": None,
    }


def add_to_totals(totals: Dict[str, Any], record: Dict[str, Any]) -> None:
    """Fold one labelled row into the running totals."""
    totals["rows"] += 1
    if record.get("needsReview"):
        totals["review"] += 1
    predicted = record.get("predicted")
    if not predicted:
        totals["blank"] += 1
        return
    confidence = record.get("confidence")
    if confidence is not None:
        totals["confidenceSum"] += float(confidence)
        totals["confidenceCount"] += 1
        totals["perLabel"][predicted] = totals["perLabel"].get(predicted, 0) + 1
    if record.get("actualLabel"):
        totals["agreementRows"] += 1
        if str(record["actualLabel"]) == str(predicted):
            totals["agreementCorrect"] += 1
    number = record.get("predictedNumber")
    if number is not None:
        value = float(number)
        totals["smallest"] = value if totals["smallest"] is None else min(totals["smallest"], value)
        totals["largest"] = value if totals["largest"] is None else max(totals["largest"], value)
        if record.get("outsideRange"):
            totals["outside"] += 1
        actual = to_number(record.get("actualLabel"))
        if actual is not None:
            totals["errorSum"] += abs(value - actual)
            totals["errorCount"] += 1


def summarise_table_run(spec: Dict[str, Any], totals: Dict[str, Any], threshold: float = 70.0) -> Dict[str, Any]:
    """Plain-English totals for the results screen — no invented numbers."""
    summary: Dict[str, Any] = {
        "task": spec.get("task"),
        "total": totals["rows"],
        "predicted": totals["rows"] - totals["blank"],
        "unreadable": totals["blank"],
        "needsReview": totals["review"],
        "thresholdPercent": threshold,
    }
    if spec.get("task") == "number":
        summary.update({
            "smallest": totals["smallest"],
            "largest": totals["largest"],
            "average": round((totals["smallest"] + totals["largest"]) / 2, 4) if totals["smallest"] is not None else None,
            "outsideTrainingRange": totals["outside"],
        })
        if totals["errorCount"]:
            summary["meanAbsoluteError"] = round(totals["errorSum"] / totals["errorCount"], 4)
            summary["scoredRows"] = totals["errorCount"]
    else:
        summary["perLabel"] = [{"label": k, "count": v}
                               for k, v in sorted(totals["perLabel"].items(), key=lambda kv: (-kv[1], kv[0]))]
        summary["averageConfidencePercent"] = (round(totals["confidenceSum"] / totals["confidenceCount"], 2)
                                               if totals["confidenceCount"] else None)
        if totals["agreementRows"]:
            summary["agreementPercent"] = round(100.0 * totals["agreementCorrect"] / totals["agreementRows"], 2)
            summary["agreementRows"] = totals["agreementRows"]
    return summary


def record_plan(name: str, plan: Dict[str, Any]) -> None:
    """Store the exact shape of the trained model beside the recipe.

    Prediction rebuilds the network from this plan, so it does not depend on the
    canvas still looking the way it did during training — and it cannot silently
    use a different model than the one that produced the score.
    """
    try:
        spec = load_spec(name)
    except TableError:
        return
    spec["plan"] = plan
    save_spec(name, spec)
