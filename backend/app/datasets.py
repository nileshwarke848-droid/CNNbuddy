"""Dataset loaders for CNNbuddy — built-in + user files."""
import csv
import io
import os
import random
import re
import shutil
from typing import List, Tuple

from torch.utils.data import DataLoader, random_split
import torch
from torchvision import datasets, transforms

CUSTOM_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "custom")
CSV_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "csv")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def get_builtin(name: str, batch_size: int = 32, download: bool = True):
    """Return (train_loader, test_loader, num_classes, in_channels, input_size)"""
    name = name.lower()
    if name in ("mnist", "fashion"):
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)) if name == "mnist" else transforms.Normalize((0.2860,), (0.3530,)),
        ])
        cls = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
        train = cls(root="./data", train=True, download=download, transform=tf)
        test = cls(root="./data", train=False, download=download, transform=tf)
        return (DataLoader(train, batch_size=batch_size, shuffle=True),
                DataLoader(test, batch_size=batch_size),
                10, 1, 28)
    elif name == "cifar10":
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train = datasets.CIFAR10(root="./data", train=True, download=download, transform=tf)
        test = datasets.CIFAR10(root="./data", train=False, download=download, transform=tf)
        return (DataLoader(train, batch_size=batch_size, shuffle=True),
                DataLoader(test, batch_size=batch_size),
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


def get_custom(name: str, batch_size: int = 32):
    """ImageFolder on backend/data/custom/<name> with an 80/20 train/test split."""
    root = _custom_dir(name)
    scanned = scan_user_folder(root)
    if scanned["total"] == 0:
        raise ValueError(f"No images found in custom dataset '{name}'. Expected one subfolder per class.")
    tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    full = datasets.ImageFolder(root, transform=tf)
    n_test = max(1, int(0.2 * len(full)))
    n_train = len(full) - n_test
    gen = torch.Generator().manual_seed(42)
    train_set, test_set = random_split(full, [n_train, n_test], generator=gen)
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True),
            DataLoader(test_set, batch_size=batch_size),
            len(full.classes), 3, 64)


def get_csv(name: str, batch_size: int = 64):
    """Return a torch TensorDataset for a CSV (label = last column, header row required)."""
    path = os.path.join(CSV_ROOT, f"{name}.csv")
    if not os.path.isfile(path):
        raise ValueError(f"CSV dataset '{name}' not found.")
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        raise ValueError("CSV needs a header row and at least 2 data rows.")
    header, data = rows[0], rows[1:]
    n_cols = len(header)
    if n_cols < 2:
        raise ValueError("CSV needs at least one feature column and a label column.")

    xs, ys = [], []
    label_map = {}
    for r in data:
        if len(r) != n_cols:
            continue
        try:
            feats = [float(v) for v in r[:-1]]
        except ValueError:
            continue  # skip non-numeric feature rows
        label_raw = r[-1].strip()
        if label_raw not in label_map:
            label_map[label_raw] = len(label_map)
        xs.append(feats)
        ys.append(label_map[label_raw])

    if len(xs) < 2:
        raise ValueError("CSV has no usable numeric rows.")
    if len(label_map) < 2:
        raise ValueError("CSV label column has fewer than 2 classes.")

    idx = list(range(len(xs)))
    random.Random(42).shuffle(idx)
    n_test = max(1, int(0.2 * len(idx)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    # Standardize with TRAIN statistics only (no leakage from the test split)
    n_feat = n_cols - 1
    feat_mean = [sum(xs[i][j] for i in train_idx) / len(train_idx) for j in range(n_feat)]
    feat_std = []
    for j in range(n_feat):
        var = sum((xs[i][j] - feat_mean[j]) ** 2 for i in train_idx) / len(train_idx)
        feat_std.append(var ** 0.5 or 1.0)
    xs = [[(v - feat_mean[j]) / feat_std[j] for j, v in enumerate(row)] for row in xs]

    train_idx, test_idx = set(train_idx), set(test_idx)

    X = torch.tensor(xs, dtype=torch.float32)
    Y = torch.tensor(ys, dtype=torch.long)
    from torch.utils.data import TensorDataset
    train_set = TensorDataset(X[list(train_idx)], Y[list(train_idx)])
    test_set = TensorDataset(X[list(test_idx)], Y[list(test_idx)])
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True),
            DataLoader(test_set, batch_size=batch_size),
            len(label_map), n_cols - 1, len(label_map))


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
