"""Dataset loaders for CNNbuddy — built-in + user files."""
import csv
import io
import os
import random
import re
import shutil
from typing import List, Tuple

from torch.utils.data import DataLoader, Dataset
import torch
from torchvision import datasets, transforms

from .paths import DATA_DIR, data_path
from . import tables as table_specs
from . import image_formats

# Teach Pillow about iPhone .heic photos once, at import, so torchvision's
# ImageFolder and the health check both see them. No-op when the plugin is absent.
image_formats.register_heif()

CUSTOM_ROOT = data_path("custom")
CSV_ROOT = data_path("csv")
BUILTIN_ROOT = DATA_DIR if os.environ.get("CNNBUDDY_DATA_DIR") else "./data"
# JPG/PNG/BMP/WEBP/TIFF/GIF always; HEIC too when pillow-heif is installed.
IMG_EXTS = image_formats.accepted_extensions()
# Data loading happens on the main process by default (safe on Windows + frozen apps).
# Opt in to background workers on Linux/macOS: CNNbuddy_NUM_WORKERS=2 ./start.sh
_NUM_WORKERS = max(0, int(os.environ.get("CNNbuddy_NUM_WORKERS", "0") or "0"))
_PIN = torch.cuda.is_available()

def _loader_kwargs():
    return {"num_workers": _NUM_WORKERS, "pin_memory": _PIN}


class _TableRowsDataset(Dataset):
    """Read and encode individual spreadsheet rows only when a batch is asked for.

    Encoding comes from backend/app/tables.py — the very same recipe used at
    prediction time, so a row is turned into numbers identically in both places.
    """

    def __init__(self, path, offsets, spec):
        self.path, self.offsets, self.spec = path, offsets, spec
        self.label_index = int(spec["labelColumn"]["index"])
        self.regression = spec.get("task") == "number"
        self._handle = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if self._handle is None or self._handle.closed:
            self._handle = open(self.path, "rb")
        self._handle.seek(self.offsets[index])
        raw = self._handle.readline().decode("utf-8", errors="replace").rstrip("\r\n")
        row = next(csv.reader([raw]))
        features, _missing, _unknown = table_specs.encode_row(row, self.spec)
        target = table_specs.label_target(row[self.label_index], self.spec)
        if target is None:                       # filtered out when the recipe was built
            target = 0.0
        x = torch.tensor(features, dtype=torch.float32)
        if self.regression:
            return x, torch.tensor([float(target)], dtype=torch.float32)
        return x, torch.tensor(int(target), dtype=torch.long)

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle is not None and not handle.closed:
            handle.close()


def get_builtin(name: str, batch_size: int = 32, download: bool = True):
    """Return (train_loader, test_loader, num_classes, in_channels, input_size)"""
    name = name.lower()
    if name in ("mnist", "fashion"):
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)) if name == "mnist" else transforms.Normalize((0.2860,), (0.3530,)),
        ])
        cls = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
        train = cls(root=BUILTIN_ROOT, train=True, download=download, transform=tf)
        test = cls(root=BUILTIN_ROOT, train=False, download=download, transform=tf)
        return (DataLoader(train, batch_size=batch_size, shuffle=True, **_loader_kwargs()),
                DataLoader(test, batch_size=batch_size, **_loader_kwargs()),
                10, 1, 28)
    elif name == "cifar10":
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train = datasets.CIFAR10(root=BUILTIN_ROOT, train=True, download=download, transform=tf)
        test = datasets.CIFAR10(root=BUILTIN_ROOT, train=False, download=download, transform=tf)
        return (DataLoader(train, batch_size=batch_size, shuffle=True, **_loader_kwargs()),
                DataLoader(test, batch_size=batch_size, **_loader_kwargs()),
                10, 3, 32)
    else:
        raise ValueError(f"Unknown dataset: {name}. Use mnist, fashion, or cifar10.")


def _custom_dir(name: str) -> str:
    return os.path.join(CUSTOM_ROOT, name)


def list_custom() -> List[dict]:
    out = []
    if not os.path.isdir(CUSTOM_ROOT):
        return out
    for name in sorted(os.listdir(CUSTOM_ROOT)):
        root = _custom_dir(name)
        if not os.path.isdir(root):
            continue
        scanned = scan_user_folder(root)
        out.append({"id": f"custom:{name}", "name": name, "kind": "images",
                    "desc": f"Your images — {scanned['total']} images, {len(scanned['classes'])} classes",
                    "classes": scanned["classes"], "counts": scanned["counts"], "total": scanned["total"]})
    return out


def list_csv() -> List[dict]:
    out = []
    if not os.path.isdir(CSV_ROOT):
        return out
    for fn in sorted(os.listdir(CSV_ROOT)):
        if fn.lower().endswith(".csv"):
            name = fn[:-4]
            path = os.path.join(CSV_ROOT, fn)
            with open(path, newline="", encoding="utf-8", errors="ignore") as f:
                rows = sum(1 for _ in f) - 1
            out.append({"id": f"csv:{name}", "name": name, "kind": "csv",
                        "desc": f"Your CSV — {max(rows,0)} rows (you pick the answer column in the Train panel)"})
    return out


def scan_user_folder(folder: str):
    """Scan a user folder: subfolder name = class label."""
    if not os.path.isdir(folder):
        return {"classes": [], "counts": {}, "total": 0}
    classes = sorted([d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))])
    counts, total = {}, 0
    for c in classes:
        files = [f for f in os.listdir(os.path.join(folder, c)) if f.lower().endswith(IMG_EXTS)]
        counts[c] = len(files)
        total += len(files)
    return {"classes": classes, "counts": counts, "total": total}


def get_custom(name: str, batch_size: int = 32, augment: bool = False):
    """ImageFolder on backend/data/custom/<name> with an 80/20 train/test split.

    augment=True applies flip/rotate/jitter to the TRAINING half only (test stays clean)."""
    root = _custom_dir(name)
    scanned = scan_user_folder(root)
    if scanned["total"] == 0:
        raise ValueError(f"No images found in custom dataset '{name}'. Expected one subfolder per class.")
    test_tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    if augment:
        train_tf = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    else:
        train_tf = test_tf
    # `extensions=` matters: torchvision's built-in list has no .gif and no .heic,
    # so without it those files would be skipped silently after the health check
    # counted them. Ours is the same list the uploader and the scan use.
    full_test = datasets.ImageFolder(root, transform=test_tf, extensions=IMG_EXTS)
    train_full = datasets.ImageFolder(root, transform=train_tf, extensions=IMG_EXTS)
    n_total = len(full_test)
    if n_total < 2:
        raise ValueError("Custom dataset needs at least 2 images before training (one is held back for testing).")
    n_test = min(max(1, int(0.2 * n_total)), n_total - 1)
    n_train = n_total - n_test
    gen = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(full_test), generator=gen).tolist()
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    from torch.utils.data import Subset
    train_set = Subset(train_full, train_idx)
    test_set = Subset(full_test, test_idx)
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True, **_loader_kwargs()),
            DataLoader(test_set, batch_size=batch_size, **_loader_kwargs()),
            len(full_test.classes), 3, 64, list(full_test.classes))


def get_table(name: str, spec: dict, batch_size: int = 64):
    """DataLoaders for a table (spreadsheet) model.

    The train/held-back split and every scaling number live in `spec`, which is
    the recipe built by backend/app/tables.py and saved beside the weights, so a
    later prediction run encodes new rows exactly the same way.

    Returns (train_loader, test_loader, task, in_features, outputs).
    """
    path = os.path.join(CSV_ROOT, f"{name}.csv")
    if not os.path.isfile(path):
        raise ValueError(f"CSV dataset '{name}' not found.")
    train_offsets = list(spec.get("trainOffsets") or [])
    test_offsets = list(spec.get("testOffsets") or [])
    if not train_offsets:
        raise ValueError("That spreadsheet has no usable training rows left.")
    if not test_offsets:
        raise ValueError("That spreadsheet has no rows left to check the score on — add more rows (20+ is sensible).")
    in_features = int(spec.get("featureCount") or 0)
    if in_features < 1:
        raise ValueError("No column in that spreadsheet could be turned into numbers.")
    outputs = 1 if spec.get("task") == "number" else max(2, len(spec.get("labels") or []))
    train_set = _TableRowsDataset(path, train_offsets, spec)
    test_set = _TableRowsDataset(path, test_offsets, spec)
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True, **_loader_kwargs()),
            DataLoader(test_set, batch_size=batch_size, **_loader_kwargs()),
            str(spec.get("task") or "category"), in_features, outputs)


_NUM_CACHE: dict = {}


def custom_num_classes(dataset: str) -> int:
    """Real class count for a custom:/csv: dataset id (cached; falls back to 10)."""
    try:
        if dataset.startswith("custom:"):
            name = dataset.split(":", 1)[1]
            root = _custom_dir(name)
            key = ("custom", name, tuple(sorted(os.listdir(root))) if os.path.isdir(root) else ())
        elif dataset.startswith("csv:"):
            name = dataset.split(":", 1)[1]
            path = os.path.join(CSV_ROOT, f"{name}.csv")
            st = os.stat(path)
            key = ("csv", name, st.st_mtime_ns, st.st_size)
        else:
            key = None
        if key is not None and key in _NUM_CACHE:
            return _NUM_CACHE[key]
    except Exception:
        key = None
    try:
        if dataset.startswith("custom:"):
            name = dataset.split(":", 1)[1]
            n = len(scan_user_folder(_custom_dir(name))["classes"])
            result = max(1, n)
        else:
            name = dataset.split(":", 1)[1]
            path = os.path.join(CSV_ROOT, f"{name}.csv")
            with open(path, newline="", encoding="utf-8", errors="ignore") as f:
                rows = list(csv.reader(f))
            labels = {r[-1].strip() for r in rows[1:] if r}
            result = max(2, len(labels))
        if key is not None:
            _NUM_CACHE[key] = result
        return result
    except Exception:
        return 10


def dataset_health(dataset: str) -> dict:
    """Plain-English health report for a custom:/csv: dataset. Read-only."""
    if dataset.startswith("csv:"):
        return _csv_health(dataset.split(":", 1)[1])
    if dataset.startswith("custom:"):
        return _image_health(dataset.split(":", 1)[1])
    return {
        "dataset": dataset,
        "kind": "builtin",
        "ok": True,
        "summary": "Built-in datasets are pre-validated and ready — no checks needed.",
        "warnings": [],
        "tips": ["Built-ins need internet on first download. After that, everything stays on this PC."],
    }


def _image_health(name: str) -> dict:
    from PIL import Image
    root = _custom_dir(name)
    if not os.path.isdir(root):
        return {"dataset": f"custom:{name}", "kind": "images", "ok": False,
                "summary": f"Dataset '{name}' not found — did you delete it?", "warnings": ["missing dataset"], "tips": []}
    classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    per_class = []
    total = 0
    corrupt = []
    min_side, max_side = None, None
    for c in classes:
        files = [f for f in os.listdir(os.path.join(root, c)) if f.lower().endswith(IMG_EXTS)]
        bad = 0
        for f in files:
            try:
                with Image.open(os.path.join(root, c, f)) as im:
                    im.verify()
                with Image.open(os.path.join(root, c, f)) as im:
                    w, h = im.size
                    if w < 8 or h < 8:
                        bad += 1
                        continue
                    lo, hi = min(w, h), max(w, h)
                    min_side = lo if min_side is None else min(min_side, lo)
                    max_side = hi if max_side is None else max(max_side, hi)
            except Exception:
                bad += 1
                corrupt.append(f"{c}/{f}")
        per_class.append({"name": c, "count": len(files) - bad, "broken": bad})
        total += len(files) - bad
    warnings, tips = [], []
    if not classes:
        warnings.append("No class subfolders found. Expected one subfolder per class (e.g. cats/, dogs/).")
    if 0 < len(per_class):
        counts = [p["count"] for p in per_class]
        lo, hi = min(counts), max(counts)
        if hi > 0 and lo / hi < 0.5:
            small = [p["name"] for p in per_class if p["count"] == lo]
            warnings.append(f"Class imbalance: '{', '.join(small)}' has {lo} images vs {hi} in the biggest class. The model will favor the big classes — add more examples or accept skewed accuracy.")
        if lo < 30:
            warnings.append(f"Some classes have fewer than 30 images — expect noisy validation scores. 100+ per class trains much better.")
        if hi < 100:
            tips.append("This is a tiny dataset — perfect for sanity checks. For real skill, 200+ images per class help a lot.")
    broken_total = len(corrupt)
    if broken_total:
        warnings.append(f"{broken_total} unreadable/too-small image(s), e.g. {corrupt[0]}. They were excluded from this report — re-export them as PNG/JPG.")
    if total >= 400:
        tips.append("Nice volume. Augmentation (🔄) plus a few epochs usually gets most CNNs in shape here.")
    summary = f"{total} usable images across {len(classes)} class(es)."
    if not classes:
        summary = "No usable images found."
    return {
        "dataset": f"custom:{name}", "kind": "images", "ok": bool(classes) and total > 0 and not warnings,
        "summary": summary, "classes": per_class, "total": total,
        "broken": broken_total, "sizeRange": [min_side, max_side] if min_side is not None else None,
        "warnings": warnings, "tips": tips,
    }


def _csv_health(name: str) -> dict:
    """Plain-English report for a spreadsheet dataset.

    Uses the very same recipe builder that training uses, so what this report
    says is what will actually happen: which columns become numbers, which are
    ignored and why, and whether the answer column is a category or a number.
    """
    path = os.path.join(CSV_ROOT, f"{name}.csv")
    if not os.path.isfile(path):
        return {"dataset": f"csv:{name}", "kind": "csv", "ok": False,
                "summary": f"CSV '{name}' not found.", "warnings": ["missing file"], "tips": [], "classes": []}
    try:
        spec = table_specs.build_spec(path, max_rows=20_000)
    except table_specs.TableError as exc:
        return {"dataset": f"csv:{name}", "kind": "csv", "ok": False,
                "summary": str(exc), "warnings": [str(exc)], "tips": [], "classes": []}

    rows = spec["rows"]
    kept = [c for c in spec["columns"] if c["kind"] != "skipped"]
    skipped = [c for c in spec["columns"] if c["kind"] == "skipped"]
    warnings, tips = [], []

    if rows["train"] < 50:
        warnings.append(f"Only {rows['train']} training rows — the score will be noisy. 200+ rows trains much more reliably.")
    if rows["skippedWidth"]:
        warnings.append(f"{rows['skippedWidth']} row(s) will be skipped because they do not match the header's column count "
                        "(a cell containing a line break does this).")
    if rows["unusableLabel"]:
        warnings.append(f"{rows['unusableLabel']} row(s) have an unusable answer in '{spec['labelColumn']['name']}' and will be ignored.")
    if rows["truncatedRows"]:
        tips.append(f"This report read the first {rows['rowLimit']:,} rows; training reads up to {table_specs.MAX_ROWS:,}.")
    for col in skipped[:5]:
        warnings.append(f"Column '{col['name']}' will be ignored — {col.get('reason') or 'not usable'}.")
    if len(skipped) > 5:
        tips.append(f"…and {len(skipped) - 5} more column(s) will be ignored.")

    counts = spec.get("labelCounts") or {}
    classes = [{"name": label, "count": int(counts.get(label, 0))} for label in spec["labels"]]
    if classes:
        lo, hi = min(c["count"] for c in classes), max(c["count"] for c in classes)
        if hi > 0 and lo / hi < 0.5:
            small = [c["name"] for c in classes if c["count"] == lo]
            warnings.append(f"Answer imbalance: '{', '.join(small[:3])}' appears {lo} time(s) vs {hi} for the commonest answer. "
                            "The model will favor the common answers.")
        if len(classes) > 20:
            tips.append(f"{len(classes)} different answers from {rows['train']} rows — that many answers needs a lot of rows to learn well.")
    if spec["task"] == "number":
        stats = spec.get("labelStats") or {}
        summary = (f"{rows['usable']} usable rows · estimating the number in '{spec['labelColumn']['name']}' "
                   f"(training values {stats.get('min'):g}…{stats.get('max'):g}) · {spec['featureCount']} input number(s) per row.")
    else:
        summary = (f"{rows['usable']} usable rows · {len(spec['labels'])} possible answers for "
                   f"'{spec['labelColumn']['name']}' · {spec['featureCount']} input number(s) per row.")

    return {
        "dataset": f"csv:{name}", "kind": "csv",
        "ok": rows["train"] >= 2 and len(kept) > 0 and not warnings,
        "summary": summary,
        "task": spec["task"],
        "taskWhy": spec["taskWhy"],
        "labelColumn": spec["labelColumn"]["name"],
        "featureCount": spec["featureCount"],
        "columns": [{"name": c["name"], "kind": c["kind"], "reason": c.get("reason", ""),
                     "width": c.get("width", 0)} for c in spec["columns"]],
        "notes": spec["notes"],
        "classes": classes,
        "usableRows": rows["usable"], "skippedRows": rows["skippedWidth"],
        "trainRows": rows["train"], "testRows": rows["test"],
        "warnings": warnings, "tips": tips,
    }


def safe_slug(name: str) -> str:
    from .tables import slugify  # one set of slug rules for the whole app
    slug = slugify(name)
    if not slug:
        raise ValueError("Dataset name is required.")
    return slug[:64]


def safe_join(root: str, rel: str) -> str:
    rel = rel.replace("\\", "/")
    parts = [p for p in rel.split("/") if p not in ("", ".", "..")]
    dest = os.path.join(root, *parts)
    if not os.path.abspath(dest).startswith(os.path.abspath(root)):
        raise ValueError("Unsafe path in upload")
    return dest


def normalize_custom_root(root: str) -> None:
    """If an upload wrapped everything in a single outer folder (e.g. mydata/reds/1.jpg),
    move its contents up so root/<class>/<img> holds."""
    scanned = scan_user_folder(root)
    if scanned["total"] > 0:
        return
    entries = [e for e in os.listdir(root) if os.path.isdir(os.path.join(root, e))]
    if len(entries) != 1:
        return
    inner = os.path.join(root, entries[0])
    inner_entries = os.listdir(inner)
    if not any(os.path.isdir(os.path.join(inner, e)) for e in inner_entries):
        return
    for e in inner_entries:
        shutil.move(os.path.join(inner, e), os.path.join(root, e))
    os.rmdir(inner)
