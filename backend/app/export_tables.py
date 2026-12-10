"""Standalone code export for spreadsheet (table) models.

The picture exporters live in ``app.export``; this is their table-model
sibling. It turns a saved recipe (``spec``) plus the user's canvas into one
runnable Python file that:

  * trains the same network ``plan_table_model`` designed, on the same file,
    with the exact same row split and encoding CNNbuddy would use,
  * evaluates honestly on the held-back rows,
  * saves weights next to the recipe, and
  * can label a *new* CSV afterwards (columns matched by name).

Contract (same as every CNNbuddy exporter): the generated code must do what
the canvas does, or refuse loudly. The generated file imports only the Python
standard library at module level — PyTorch loads inside the functions that
need it — so this module itself never imports torch and stays unit-testable
without it (see backend/tests/test_export_tables.py).
"""

import pprint
from typing import Any, Dict, List

from .model_limits import plan_table_model

# Ops the generated script's build_model() knows how to construct — must stay
# in step with app.model.table_model_from_plan.
_SUPPORTED_OPS = frozenset(
    {"linear", "dropout", "batchnorm", "layernorm", "alphadropout", "noise", "activation"}
)


class TableExportError(ValueError):
    """Refusal with a sentence a beginner can act on."""


def _task_outputs(spec: Dict[str, Any]) -> int:
    if str(spec.get("task") or "category") == "number":
        return 1
    return max(2, len(spec.get("labels") or []))


def _doc_info(spec: Dict[str, Any], plan: Dict[str, Any]) -> str:
    lines = [
        f"Source spreadsheet : {spec.get('sourceFile') or 'unknown file'}",
        f"Task               : {'estimate the number in' if spec.get('task') == 'number' else 'pick the group (category) from'} "
        f"column \"{(spec.get('labelColumn') or {}).get('name', '?')}\"",
        f"Numbers per row    : {spec.get('featureCount')}",
        f"Network parameters : {plan.get('parameters'):,}",
        "",
        "Blocks used (in canvas order):",
    ]
    for item in plan.get("used") or []:
        lines.append(f"  + {item}")
    skipped = plan.get("skipped") or []
    if skipped:
        lines.append("")
        lines.append("Blocks left out (a spreadsheet row has no pixels):")
        for item in skipped:
            lines.append(f"  - {item}")
    if plan.get("fallback"):
        lines.append("")
        lines.append("NOTE: your canvas had no Dense block, so this script uses CNNbuddy's")
        lines.append("standard small spreadsheet network (the same fallback the app uses).")
    lines.append("")
    lines.append("Recipe notes:")
    for note in spec.get("notes") or []:
        lines.append(f"  * {note}")
    return "\n".join(lines)


def export_table_code(spec: Dict[str, Any], layers: List[Dict[str, Any]]) -> str:
    """Build the standalone script. Raises TableExportError on refusal."""
    if not isinstance(spec, dict) or not spec.get("columns"):
        raise TableExportError(
            "That spreadsheet has no recipe yet — train it in CNNbuddy first, then export."
        )
    task = "number" if str(spec.get("task") or "category") == "number" else "category"
    features = int(spec.get("featureCount") or 0)
    if features < 1:
        raise TableExportError(
            "No column in that spreadsheet could be turned into numbers, so there is nothing to export."
        )
    outputs = _task_outputs(spec)
    plan = plan_table_model(layers or [], features, outputs, task=task)
    steps = plan.get("steps") or []
    if not steps:
        raise TableExportError(
            "Your canvas produced no usable spreadsheet blocks — add a Dense block and export again."
        )
    unknown = sorted({str(s.get("op")) for s in steps} - _SUPPORTED_OPS)
    if unknown:
        raise TableExportError(
            "This export cannot honestly build: unsupported block step(s) "
            + ", ".join(unknown)
            + ". Retrain in CNNbuddy and export again."
        )

    header = f'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CNNbuddy spreadsheet model — standalone script (generated, do not re-generate by hand).

{_doc_info(spec, plan)}

How to run (needs Python 3.10+ and PyTorch:  pip install torch):

  Train on the spreadsheet this recipe came from:
      python table_model.py --csv "{spec.get('sourceFile') or 'your_file.csv'}"

  Label a NEW spreadsheet afterwards (columns matched by name):
      python table_model.py --csv new_rows.csv --predict

Training hyperparameters are plain numbers below (--epochs, --lr, --batch-size) —
edit them or pass them on the command line.

Honesty rules baked in, same as CNNbuddy itself:
  * the held-back rows are never trained on, only scored;
  * category confidence below 0.70 is flagged needs_review;
  * a predicted number outside the range it learned from is flagged;
  * correlation in your data is not causation.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys

SPEC = @@SPEC@@

PLAN = @@PLAN@@
'''
    spec_lit = pprint.pformat(spec, width=100, sort_dicts=False)
    plan_lit = pprint.pformat(plan, width=100, sort_dicts=False)
    header = header.replace("@@SPEC@@", spec_lit).replace("@@PLAN@@", plan_lit)
    code = header + _BODY
    # sanity: the assembled file must at least parse
    import ast

    try:
        ast.parse(code)
    except SyntaxError as exc:  # pragma: no cover - would be a template bug
        raise TableExportError(f"internal error while generating the script: {exc}") from exc
    return code


# ---------------------------------------------------------------------------
# The body of the generated file. Kept as a plain string (not an f-string) so
# braces in the code are never touched; only @@SPEC@@ / @@PLAN@@ are replaced
# above — here they are replaced with "None" placeholders because the real
# literals were already injected into the header. Module-level imports are
# standard library only; torch is imported inside the functions that need it,
# which is what lets the test suite execute this file without PyTorch.
# ---------------------------------------------------------------------------

_BODY = '''
# --- encoding: mirrors backend/app/tables.py exactly -----------------------

_CURRENCY = "$\\u20ac\\u00a3\\u20b9\\u00a5\\u20bd\\u20a9"
_THOUSANDS = re.compile(r"^[+-]?\\d{1,3}(,\\d{3})+(\\.\\d+)?$")


def to_number(text):
    """Best-effort plain number parse. None for blank or non-numeric text."""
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
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def clean(text):
    return str("" if text is None else text).strip()


def kept_columns(spec):
    return [c for c in spec["columns"]
            if c.get("kind") in ("number", "category") and c.get("slot") is not None]


def encode_row(row, spec):
    """One raw CSV row -> the model's input numbers (same rules as CNNbuddy)."""
    features = [0.0] * int(spec.get("featureCount") or 0)
    missing = unknown = 0
    for col in kept_columns(spec):
        index = int(col["index"])
        cell = clean(row[index]) if index < len(row) else ""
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


def label_target(cell, spec):
    """Training target for one answer cell: class index, or scaled number."""
    text = clean(cell)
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


def unscale_number(value, spec):
    stats = spec.get("labelStats") or {}
    return float(value) * float(stats.get("std") or 1.0) + float(stats.get("mean") or 0.0)


def decode_label(index, spec):
    labels = spec.get("labels") or []
    if 0 <= int(index) < len(labels):
        return labels[int(index)]
    return ""


# --- reading the spreadsheet ----------------------------------------------

def read_header(path):
    with open(path, "rb") as handle:
        line = handle.readline()
        if not line.strip():
            sys.exit("That file is empty - a spreadsheet needs a header row of column names.")
        try:
            header = next(csv.reader([line.decode("utf-8", errors="replace").rstrip("\\r\\n")]))
        except (csv.Error, StopIteration) as exc:
            sys.exit(f"Could not read the header row: {exc}")
    header = [clean(h) for h in header]
    if len(header) < 2:
        sys.exit("A spreadsheet needs at least two columns: something to learn from, and the answer.")
    return header


def read_row(handle, offset):
    handle.seek(offset)
    raw = handle.readline()
    if not raw:
        return None
    try:
        return next(csv.reader([raw.decode("utf-8", errors="replace").rstrip("\\r\\n")]))
    except (csv.Error, StopIteration):
        return None


def require_same_file(path):
    """The recipe's byte offsets only mean something for the original file.

    Header must match exactly and every recorded row must still be there;
    otherwise we refuse loudly instead of training on the wrong rows.
    """
    expected = list(SPEC.get("header") or [])
    actual = read_header(path)
    if actual != expected:
        sys.exit(
            "This script was made for a spreadsheet with different columns:\\n"
            f"  expected: {expected}\\n"
            f"  got     : {actual}\\n"
            "Re-export from CNNbuddy for this file, or pass the original file."
        )
    offsets = list(SPEC.get("trainOffsets") or []) + list(SPEC.get("testOffsets") or [])
    if not offsets:
        sys.exit("The recipe has no usable rows in it - retrain in CNNbuddy and export again.")
    with open(path, "rb") as handle:
        width = len(expected)
        for offset in offsets:
            row = read_row(handle, offset)
            if row is None or len(row) != width or not any(clean(c) for c in row):
                sys.exit(
                    "This file has changed since the recipe was built (rows moved or were "
                    "edited), so its saved row positions no longer point at the right data. "
                    "Re-export from CNNbuddy with the current file."
                )
    return len(offsets)


def collect_rows(path, offsets):
    """(features, target) pairs for the given byte offsets, skipping nothing silently."""
    features_out, target_out = [], []
    skipped = 0
    with open(path, "rb") as handle:
        for offset in offsets:
            row = read_row(handle, offset)
            if row is None:
                skipped += 1
                continue
            label_index = int((SPEC.get("labelColumn") or {}).get("index") or 0)
            target = label_target(row[label_index] if label_index < len(row) else "", SPEC)
            if target is None:
                skipped += 1
                continue
            feats, _missing, _unknown = encode_row(row, SPEC)
            features_out.append(feats)
            target_out.append(target)
    if skipped:
        print(f"note: skipped {skipped} row(s) whose answer could not be read.")
    if not features_out:
        sys.exit("No usable rows remained - retrain in CNNbuddy and export again.")
    return features_out, target_out


# --- model (built from PLAN; torch loads here) -----------------------------

def build_model(plan):
    import torch
    import torch.nn as nn

    class GaussianNoise(nn.Module):
        def __init__(self, std):
            super().__init__()
            self.std = float(std)

        def forward(self, x):
            if self.training and self.std > 0:
                return x + torch.randn_like(x) * self.std
            return x

    activations = {
        "relu": nn.ReLU,
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
        "elu": nn.ELU,
        "selu": nn.SELU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "swish": nn.SiLU,
        "mish": nn.Mish,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "softmax": lambda: nn.Softmax(dim=1),
        "hardtanh": nn.Hardtanh,
        "prelu": nn.PReLU,
    }
    modules = []
    for step in plan.get("steps") or []:
        op = step.get("op")
        if op == "linear":
            modules.append(nn.Linear(int(step["in"]), int(step["out"])))
        elif op == "dropout":
            modules.append(nn.Dropout(float(step["rate"])))
        elif op == "batchnorm":
            modules.append(nn.BatchNorm1d(int(step["width"])))
        elif op == "layernorm":
            modules.append(nn.LayerNorm(int(step["width"])))
        elif op == "alphadropout":
            modules.append(nn.AlphaDropout(float(step["rate"])))
        elif op == "noise":
            modules.append(GaussianNoise(float(step["std"])))
        elif op == "activation":
            kind = str(step.get("kind"))
            factory = activations.get(kind)
            if factory is None:
                sys.exit(f"This script does not know the activation '{kind}' - re-export from CNNbuddy.")
            modules.append(factory())
        else:
            sys.exit(f"This script does not understand block step '{op}' - re-export from CNNbuddy.")
    model = nn.Sequential(*modules)
    expected = int(plan.get("parameters") or 0)
    actual = sum(p.numel() for p in model.parameters())
    if expected and abs(actual - expected) > 8:
        sys.exit(
            f"The script's network does not match its recipe (recipe says {expected:,} "
            f"parameters, built {actual:,}) - re-export from CNNbuddy."
        )
    return model


# --- training --------------------------------------------------------------

def train(csv_path, epochs=20, lr=0.001, batch_size=64, seed=42, out_path="table_model.pt"):
    import torch
    import torch.nn as nn

    checked = require_same_file(csv_path)
    print(f"recipe ok: {checked} recorded rows still present in {os.path.basename(csv_path)}")

    train_feats, train_targets = collect_rows(csv_path, list(SPEC.get("trainOffsets") or []))
    test_feats, test_targets = collect_rows(csv_path, list(SPEC.get("testOffsets") or []))
    print(f"training rows: {len(train_feats):,}  |  held-back rows: {len(test_feats):,}")

    task = str(SPEC.get("task") or "category")
    is_number = task == "number"
    outputs = 1 if is_number else max(2, len(SPEC.get("labels") or []))

    torch.manual_seed(seed)
    random.seed(seed)
    model = build_model(PLAN)
    x_train = torch.tensor(train_feats, dtype=torch.float32)
    y_train = torch.tensor(train_targets, dtype=torch.float32 if is_number else torch.long)
    x_test = torch.tensor(test_feats, dtype=torch.float32)
    y_test = torch.tensor(test_targets, dtype=torch.float32 if is_number else torch.long)

    criterion = nn.MSELoss() if is_number else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    has_bn = any(isinstance(m, nn.BatchNorm1d) for m in model.modules())
    n = x_train.shape[0]
    batch_size = max(1, min(int(batch_size), n))

    print(f"task: {'estimate a number' if is_number else 'pick one of %d groups' % outputs}"
          f" | {sum(p.numel() for p in model.parameters()):,} parameters | lr {lr:g}"
          f" | {epochs} epoch(s) | batch {batch_size}")

    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = list(range(n))
        random.Random(seed + epoch).shuffle(order)
        total_loss = 0.0
        seen = 0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            # BatchNorm cannot learn from a single row; score it with the
            # running statistics instead of crashing or silently dropping it.
            singleton = has_bn and xb.shape[0] == 1
            if singleton:
                model.eval()
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out.squeeze(-1) if is_number else out, yb)
            loss.backward()
            optimizer.step()
            if singleton:
                model.train()
            total_loss += float(loss.item()) * len(idx)
            seen += len(idx)
        avg_loss = total_loss / max(1, seen)

        model.eval()
        with torch.no_grad():
            test_out = model(x_test)
            if is_number:
                pred = test_out.squeeze(-1)
                mae_scaled = float(torch.mean(torch.abs(pred - y_test)).item())
                mae = mae_scaled * float((SPEC.get("labelStats") or {}).get("std") or 1.0)
                score = f"held-back MAE {mae:.4g} (in the column's own units)"
            else:
                correct = int((test_out.argmax(dim=1) == y_test).sum().item())
                acc = correct / max(1, y_test.shape[0])
                score = f"held-back accuracy {acc * 100:.1f}% ({correct}/{y_test.shape[0]})"
        print(f"epoch {epoch}/{epochs}  loss {avg_loss:.4f}  |  {score}")

    payload = {"cnnbuddy": "table-model", "version": 1, "spec": SPEC, "plan": PLAN,
               "state_dict": model.state_dict()}
    torch.save(payload, out_path)
    print(f"saved {out_path} ({os.path.getsize(out_path):,} bytes)")
    print(f"label a new spreadsheet with:  python {os.path.basename(sys.argv[0])}"
          f" --csv new_rows.csv --predict")
    return out_path


# --- labelling a new spreadsheet ------------------------------------------

def predict(csv_path, weights_path="table_model.pt", out_path="predictions.csv"):
    import torch

    if not os.path.isfile(weights_path):
        sys.exit(f"No trained weights at '{weights_path}' - run the training command first.")
    try:
        payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:  # older torch without weights_only
        payload = torch.load(weights_path, map_location="cpu")
    except Exception as exc:
        sys.exit(f"Could not read '{weights_path}': {exc}")
    if not isinstance(payload, dict) or payload.get("cnnbuddy") != "table-model":
        sys.exit(f"'{weights_path}' is not a CNNbuddy spreadsheet model file.")
    if payload.get("spec") != SPEC:
        sys.exit(
            "The saved weights were trained with a different recipe than this script "
            "embeds - re-export from CNNbuddy (or label with the script that made them)."
        )

    header = read_header(csv_path)
    wanted = {}
    missing = []
    for col in kept_columns(SPEC):
        name = str(col.get("name") or "")
        if name in header:
            wanted[col] = header.index(name)
        else:
            missing.append(name)
    if missing:
        sys.exit(
            "This spreadsheet is missing column(s) the model needs: "
            + ", ".join(missing)
            + ". Columns are matched by name, so order does not matter."
        )

    model = build_model(payload.get("plan") or PLAN)
    model.load_state_dict(payload.get("state_dict") or {})
    model.eval()

    task = str(SPEC.get("task") or "category")
    is_number = task == "number"
    stats = SPEC.get("labelStats") or {}
    low, high = stats.get("min"), stats.get("max")

    rows_written = 0
    needs_review_count = 0
    with open(csv_path, "r", newline="", encoding="utf-8", errors="replace") as src, \
            open(out_path, "w", newline="", encoding="utf-8") as dst:
        reader = csv.reader(src)
        next(reader, None)  # header
        if is_number:
            writer = csv.writer(dst)
            writer.writerow(["row", "value", "outside_range", "needs_review"])
        else:
            writer = csv.writer(dst)
            writer.writerow(["row", "prediction", "confidence", "second_guess", "needs_review"])
        batch = []
        batch_rows = []

        def flush():
            nonlocal rows_written, needs_review_count
            if not batch:
                return
            import torch as _t
            with _t.no_grad():
                out = model(_t.tensor(batch, dtype=_t.float32))
                if is_number:
                    values = out.squeeze(-1)
                    for row_no, value in zip(batch_rows, values.tolist()):
                        number = unscale_number(float(value), SPEC)
                        outside = bool((low is not None and number < float(low)) or
                                       (high is not None and number > float(high)))
                        writer.writerow([row_no, f"{number:.6g}", "yes" if outside else "no",
                                         "yes" if outside else "no"])
                        rows_written += 1
                        needs_review_count += 1 if outside else 0
                else:
                    probs = _t.softmax(out, dim=1)
                    for row_no, p in zip(batch_rows, probs.tolist()):
                        ranked = sorted(range(len(p)), key=lambda i: -p[i])
                        best = ranked[0]
                        conf = float(p[best])
                        second = decode_label(ranked[1], SPEC) if len(ranked) > 1 else ""
                        review = conf < 0.70
                        writer.writerow([row_no, decode_label(best, SPEC), f"{conf:.3f}",
                                         second, "yes" if review else "no"])
                        rows_written += 1
                        needs_review_count += 1 if review else 0
            batch.clear()
            batch_rows.clear()

        for row_no, row in enumerate(reader, start=1):
            if not any(clean(c) for c in row):
                continue
            feats, _m, _u = encode_row(row, SPEC)
            batch.append(feats)
            batch_rows.append(row_no)
            if len(batch) >= 256:
                flush()
        flush()

    print(f"wrote {out_path}: {rows_written:,} row(s) labelled"
          + (f", {needs_review_count:,} flagged for review" if needs_review_count else ""))
    print("Confidence is the model's opinion, not accuracy - and a pattern in your")
    print("data is correlation, not cause.")


def main():
    parser = argparse.ArgumentParser(
        description="CNNbuddy spreadsheet model - train it or label a new file with it.")
    parser.add_argument("--csv", required=True, help="the spreadsheet (.csv) to use")
    parser.add_argument("--predict", action="store_true",
                        help="label a new spreadsheet with saved weights instead of training")
    parser.add_argument("--epochs", type=int, default=20, help="training epochs (default 20)")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate (default 0.001)")
    parser.add_argument("--batch-size", type=int, default=64, help="batch size (default 64)")
    parser.add_argument("--seed", type=int, default=42, help="shuffle seed (default 42)")
    parser.add_argument("--out", default="table_model.pt",
                        help="where to save the trained weights (default table_model.pt)")
    parser.add_argument("--predictions", default="predictions.csv",
                        help="where to write labels in --predict mode (default predictions.csv)")
    args = parser.parse_args()

    if not os.path.isfile(args.csv):
        sys.exit(f"Spreadsheet not found: {args.csv}")
    if args.predict:
        predict(args.csv, weights_path=args.out, out_path=args.predictions)
    else:
        train(args.csv, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
              seed=args.seed, out_path=args.out)


if __name__ == "__main__":
    main()
'''
