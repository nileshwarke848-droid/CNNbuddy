#!/usr/bin/env python3
"""Fetch CNNbuddy's real datasets and normalise them for the native engine.

This is the data half of the native app — Python does what Python is fastest
at: HTTP, gzip, pickle, hashing. The C++ engine only ever reads the plain
layout this script produces (see native/core/dataset.hpp):

    data/native/<name>/meta.json    provenance, counts, normalisation
    data/native/<name>/train_x.bin  uint8 images  N×C×H×W (channels first)
    data/native/<name>/train_y.bin  uint8 labels   N bytes
    data/native/<name>/test_x.bin   … same for the test split
    data/native/<name>/test_y.bin

Every byte written is sha256-verified and pinned in meta.json; the C++
loader re-checks that file sizes match the declared counts before training.

Sources: official mirrors first (works on a normal machine), then GitHub
mirrors through api.github.com (works in restricted sandboxes). CIFAR-10 is
large (~170 MB) — it is attempted by default, skipped with a clear message
when the network says no, and can be disabled with --skip-cifar.

Usage:
    python3 native/tools/fetch_datasets.py [--only mnist,fashion] [--data-dir DIR]
                                           [--skip-cifar] [--force]
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import pickle
import struct
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Per-channel normalisation — the same numbers backend/app/datasets.py uses,
# so the native engine and the full app learn from identically scaled pixels.
STATS = {
    "mnist": {"mean": [0.1307], "std": [0.3081], "classes": 10},
    "fashion": {"mean": [0.2860], "std": [0.3530], "classes": 10},
    "cifar10": {"mean": [0.4914, 0.4822, 0.4465], "std": [0.2470, 0.2435, 0.2616], "classes": 10},
}

IDX_NAMES = {
    "mnist": ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
              "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"],
    "fashion": ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
                "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"],
}

# Official mirrors first (full internet), then GitHub mirrors (restricted
# sandboxes where only github hosts are reachable).
SOURCES = {
    "mnist": [
        "https://ossci-datasets.s3.amazonaws.com/mnist/{}",
        "github:fgnt/mnist/{}",
    ],
    "fashion": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/{}",
        "github:zalandoresearch/fashion-mnist/data/fashion/{}",
    ],
    "cifar10": [
        # The *binary* variant: plain records (1 label byte + 3072 pixel bytes),
        # no pickle, no numpy — Python parses it with the stdlib alone.
        "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
    ],
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CNNbuddy-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise IOError(f"HTTP {resp.status} for {url}")
        return resp.read()


def github_get(spec: str) -> bytes:
    """github:owner/repo/path[/more] → file bytes via api.github.com."""
    repo_path = spec[len("github:"):]
    parts = repo_path.split("/")
    owner, repo = parts[0], parts[1]
    path = "/".join(parts[2:])
    api = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
    meta = json.loads(http_get(api, timeout=30))
    if isinstance(meta, dict) and "content" in meta and meta.get("encoding") == "base64":
        import base64
        return base64.b64decode(meta["content"])
    if isinstance(meta, dict) and "sha" in meta:  # >1 MB → blob endpoint
        import base64
        blob = json.loads(http_get(
            f"https://api.github.com/repos/{owner}/{repo}/git/blobs/{meta['sha']}", timeout=120))
        return base64.b64decode(blob["content"])
    raise IOError(f"unexpected GitHub API reply for {api}")


def fetch_first(sources, name: str, timeout: int) -> tuple[bytes, str]:
    """Try each source template until one yields bytes. Returns (data, source)."""
    errors = []
    for tmpl in sources:
        url = tmpl.format(name) if "{}" in tmpl else tmpl
        try:
            print(f"  trying {url} ...", flush=True)
            if url.startswith("github:"):
                data = github_get(url)
                used = "https://github.com/" + url[len("github:"):].split("/", 2)[0] + "/" + \
                       url[len("github:"):].split("/", 2)[1]
            else:
                data = http_get(url, timeout=timeout)
                used = url
            print(f"  ok: {len(data) // 1024} KB from {used}", flush=True)
            return data, used
        except Exception as exc:  # noqa: BLE001 — report and try next source
            errors.append(f"{url}: {exc}")
            print(f"  failed: {exc}", flush=True)
    raise IOError("all sources failed:\n    " + "\n    ".join(errors))


def gunzip(data: bytes) -> bytes:
    return gzip.decompress(data)


def parse_idx_images(blob: bytes) -> tuple[int, int, int, bytes]:
    magic, n, rows, cols = struct.unpack(">IIII", blob[:16])
    if magic != 2051:
        raise IOError(f"bad images magic {magic}")
    payload = blob[16:]
    if len(payload) != n * rows * cols:
        raise IOError("images payload length mismatch")
    return n, rows, cols, payload


def parse_idx_labels(blob: bytes) -> tuple[int, bytes]:
    magic, n = struct.unpack(">II", blob[:8])
    if magic != 2049:
        raise IOError(f"bad labels magic {magic}")
    payload = blob[8:]
    if len(payload) != n:
        raise IOError("labels payload length mismatch")
    return n, payload


def write_dataset(out_dir: str, name: str, ch: int, size: int,
                  train_x: bytes, train_y: bytes, test_x: bytes, test_y: bytes,
                  source: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    files = {
        "train_x.bin": train_x, "train_y.bin": train_y,
        "test_x.bin": test_x, "test_y.bin": test_y,
    }
    sums = {}
    for fname, data in files.items():
        path = os.path.join(out_dir, fname)
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sums[fname] = sha256_bytes(data)
    meta = {
        "name": name,
        "classes": STATS[name]["classes"],
        "channels": ch,
        "image_size": size,
        "train_count": len(train_y),
        "test_count": len(test_y),
        "mean": STATS[name]["mean"],
        "std": STATS[name]["std"],
        "source": source,
        "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "sha256": sums,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    return meta


def fetch_idx_dataset(name: str, out_dir: str, force: bool) -> dict:
    if not force and os.path.exists(os.path.join(out_dir, "meta.json")):
        print(f"{name}: already present, skipping (--force to refetch)")
        with open(os.path.join(out_dir, "meta.json"), encoding="utf-8") as f:
            return json.load(f)
    blobs = {}
    sources = SOURCES[name]
    for fname in IDX_NAMES[name]:
        print(f"{name}: fetching {fname}")
        data, used = fetch_first(sources, fname, timeout=60)
        blobs[fname] = (gunzip(data), used)
    (tr_x, src1), (tr_y, _), (te_x, _), (te_y, _) = (
        blobs[IDX_NAMES[name][0]], blobs[IDX_NAMES[name][1]],
        blobs[IDX_NAMES[name][2]], blobs[IDX_NAMES[name][3]])
    n, rows, cols, tr_px = parse_idx_images(tr_x)
    n2, tr_lb = parse_idx_labels(tr_y)
    if n != n2:
        raise IOError("train images/labels count mismatch")
    n3, rows3, cols3, te_px = parse_idx_images(te_x)
    n4, te_lb = parse_idx_labels(te_y)
    if n3 != n4 or (rows, cols) != (rows3, cols3):
        raise IOError("test images/labels mismatch")
    if rows != cols:
        raise IOError("expected square images")
    meta = write_dataset(out_dir, name, 1, rows, tr_px, tr_lb, te_px, te_lb, src1)
    print(f"{name}: {n} train / {n3} test images {rows}×{cols}×1 written + sha256 pinned")
    return meta


def fetch_cifar10(out_dir: str, force: bool) -> dict:
    if not force and os.path.exists(os.path.join(out_dir, "meta.json")):
        print("cifar10: already present, skipping (--force to refetch)")
        with open(os.path.join(out_dir, "meta.json"), encoding="utf-8") as f:
            return json.load(f)
    print("cifar10: fetching cifar-10-binary.tar.gz (~162 MB)")
    data, used = fetch_first(SOURCES["cifar10"], "", timeout=300)
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        def read_batch(member_name: str) -> tuple[bytes, bytes]:
            fh = tar.extractfile(member_name)
            if fh is None:
                raise IOError(f"missing {member_name} in tarball")
            blob = fh.read()
            rec = 1 + 3072  # 1 label byte + 1024×3 channel planes
            if len(blob) % rec != 0:
                raise IOError(f"{member_name}: unexpected length {len(blob)}")
            n = len(blob) // rec
            px = bytearray(n * 3072)
            lb = bytearray(n)
            for i in range(n):
                row = blob[i * rec:(i + 1) * rec]
                lb[i] = row[0]
                # file layout is already R,G,B planes → channels-first 3×32×32
                px[i * 3072:(i + 1) * 3072] = row[1:]
            return bytes(px), bytes(lb)

        tr_x = bytearray()
        tr_lb = bytearray()
        for i in range(1, 6):
            x, y = read_batch(f"cifar-10-batches-binary/data_batch_{i}.bin")
            tr_x += x
            tr_lb += y
        te_x, te_lb = read_batch("cifar-10-batches-binary/test_batch.bin")
    meta = write_dataset(out_dir, "cifar10", 3, 32, bytes(tr_x), bytes(tr_lb),
                         te_x, te_lb, used)
    print(f"cifar10: {len(tr_lb)} train / {len(te_lb)} test images 32×32×3 written + sha256 pinned")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma list: mnist,fashion,cifar10")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--skip-cifar", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    wanted = [w.strip() for w in args.only.split(",") if w.strip()] or \
             ["mnist", "fashion", "cifar10"]
    if args.skip_cifar:
        wanted = [w for w in wanted if w != "cifar10"]

    failures = []
    for name in wanted:
        if name not in SOURCES:
            print(f"unknown dataset '{name}' — choose from {', '.join(SOURCES)}")
            failures.append(name)
            continue
        out_dir = os.path.join(args.data_dir, "native", name)
        print(f"== {name} → {out_dir}")
        try:
            if name == "cifar10":
                fetch_cifar10(out_dir, args.force)
            else:
                fetch_idx_dataset(name, out_dir, args.force)
        except Exception as exc:  # noqa: BLE001 — honest skip, never fake success
            print(f"{name}: SKIPPED — {exc}")
            failures.append(name)

    if failures:
        print("\nnot fetched: " + ", ".join(failures) +
              "\n(cifar10 is a large download; a normal machine with internet "
              "can rerun this script later — the rest of the app works without it)")
        return 0  # partial success is fine: install continues, UI shows availability
    print("\nall requested datasets fetched and checksum-pinned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
