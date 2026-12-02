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

CUSTOM_ROOT = data_path("custom")
CSV_ROOT = data_path("csv")
BUILTIN_ROOT = DATA_DIR if os.environ.get("CNNBUDDY_DATA_DIR") else "./data"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# Data loading happens on the main process by default (safe on Windows + frozen apps).
# Opt in to background workers on Linux/macOS: CNNbuddy_NUM_WORKERS=2 ./start.sh
_NUM_WORKERS = max(0, int(os.environ.get("CNNbuddy_NUM_WORKERS", "0") or "0"))
_PIN = torch.cuda.is_available()

def _loader_kwargs():
    return {"num_workers": _NUM_WORKERS, "pin_memory": _PIN}


class _CsvRowsDataset(Dataset):
    """Read and normalize individual CSV rows only when a DataLoader requests a batch."""
    def __init__(self, path, offsets, labels, means, stds):
        self.path, self.offsets, self.labels = path, offsets, labels
        self.means, self.stds = means, stds
        self._handle = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if self._handle is None or self._handle.closed:
            self._handle = open(self.path, "rb")
        self._handle.seek(self.offsets[index])
        row = next(csv.reader([self._handle.readline().decode("utf-8", errors="ignore")]))
        values = [(float(value) - self.means[i]) / self.stds[i] for i, value in enumerate(row[:-1])]
        return torch.tensor(values, dtype=torch.float32), torch.tensor(self.labels[index], dtype=torch.long)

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
                        "desc": f"Your CSV — {max(rows,0)} rows (label = last column)"})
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
    full_test = datasets.ImageFolder(root, transform=test_tf)
    train_full = datasets.ImageFolder(root, transform=train_tf)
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
            len(full_test.classes), 3, 64)


def get_csv(name: str, batch_size: int = 64):
    """Create lazy CSV datasets: only offsets/labels are indexed; features load per batch."""
    path = os.path.join(CSV_ROOT, f"{name}.csv")
    if not os.path.isfile(path):
        raise ValueError(f"CSV dataset '{name}' not found.")
    with open(path, "rb") as f:
        header_line = f.readline().decode("utf-8", errors="ignore")
        header = next(csv.reader([header_line]), [])
        n_cols = len(header)
        if n_cols < 2:
            raise ValueError("CSV needs a header row, at least one feature column, and a label column.")
        offsets, labels, label_map = [], [], {}
        while True:
            offset = f.tell()
            raw = f.readline()
            if not raw:
                break
            try:
                row = next(csv.reader([raw.decode("utf-8", errors="ignore")]))
                if len(row) != n_cols:
                    continue
                [float(value) for value in row[:-1]]
            except (ValueError, csv.Error, StopIteration):
                continue
            label = row[-1].strip()
            if label not in label_map:
                label_map[label] = len(label_map)
            offsets.append(offset)
            labels.append(label_map[label])

    if len(offsets) < 2:
        raise ValueError("CSV has no usable numeric rows (each row must fit on one line).");
    if len(label_map) < 2:
        raise ValueError("CSV label column has fewer than 2 classes.")

    indices = list(range(len(offsets)))
    random.Random(42).shuffle(indices)
    n_test = max(1, int(0.2 * len(indices)))
    test_idx, train_idx = indices[:n_test], indices[n_test:]

    # Two passes over training rows for stable normalization; never use test rows.
    n_feat = n_cols - 1
    sums = [0.0] * n_feat
    with open(path, "rb") as f:
        for index in train_idx:
            f.seek(offsets[index])
            row = next(csv.reader([f.readline().decode("utf-8", errors="ignore")]))
            for j, value in enumerate(row[:-1]):
                sums[j] += float(value)
    feat_mean = [value / len(train_idx) for value in sums]
    variances = [0.0] * n_feat
    with open(path, "rb") as f:
        for index in train_idx:
            f.seek(offsets[index])
            row = next(csv.reader([f.readline().decode("utf-8", errors="ignore")]))
            for j, value in enumerate(row[:-1]):
                variances[j] += (float(value) - feat_mean[j]) ** 2
    feat_std = [(variance / len(train_idx)) ** 0.5 or 1.0 for variance in variances]

    train_set = _CsvRowsDataset(path, [offsets[i] for i in train_idx], [labels[i] for i in train_idx], feat_mean, feat_std)
    test_set = _CsvRowsDataset(path, [offsets[i] for i in test_idx], [labels[i] for i in test_idx], feat_mean, feat_std)
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True, **_loader_kwargs()),
            DataLoader(test_set, batch_size=batch_size, **_loader_kwargs()),
            len(label_map), n_cols - 1, n_cols - 1)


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
    path = os.path.join(CSV_ROOT, f"{name}.csv")
    warnings, tips = [], []
    if not os.path.isfile(path):
        return {"dataset": f"csv:{name}", "kind": "csv", "ok": False,
                "summary": f"CSV '{name}' not found.", "warnings": ["missing file"], "tips": []}
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        return {"dataset": f"csv:{name}", "kind": "csv", "ok": False,
                "summary": "Needs a header row and at least 2 data rows.", "warnings": ["too few rows"], "tips": []}
    header, data = rows[0], rows[1:]
    n_cols = len(header)
    usable = 0
    bad = 0
    for r in data:
        if len(r) != n_cols:
            bad += 1
            continue
        try:
            [float(v) for v in r[:-1]]
            usable += 1
        except ValueError:
            bad += 1
    labels = {r[-1].strip() for r in data if r}
    counts = {}
    for r in data:
        if r:
            counts[r[-1].strip()] = counts.get(r[-1].strip(), 0) + 1
    if usable < 50:
        warnings.append(f"Only {usable} numeric rows — validation will be noisy. 200+ rows trains much more reliably.")
    if bad:
        warnings.append(f"{bad} row(s) skipped (wrong width or non-numeric features).")
    if len(labels) < 2:
        warnings.append("Label column has fewer than 2 classes.")
    elif len(labels) > 20:
        tips.append(f"{len(labels)} classes — CSV mode trains a compact MLP; that many classes may be hard without more rows.")
    if counts:
        lo, hi = min(counts.values()), max(counts.values())
        if hi > 0 and lo / hi < 0.5:
            warnings.append("Class imbalance detected — some labels appear much less often. Accuracy will be skewed.")
    return {
        "dataset": f"csv:{name}", "kind": "csv", "ok": usable >= 2 and len(labels) >= 2 and not warnings,
        "summary": f"{usable} usable rows · {len(labels)} classes · {n_cols - 1} feature column(s).",
        "usableRows": usable, "skippedRows": bad, "classes": sorted(labels),
        "warnings": warnings, "tips": tips,
    }


def safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_")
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
