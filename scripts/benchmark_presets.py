#!/usr/bin/env python3
"""Train every pre-made architecture for 1 epoch on a small local dataset and
record the real results to backend/data/preset_results.json.

Usage:  python scripts/benchmark_presets.py [dataset]
  dataset: a custom:<name> dataset id that exists in backend/data/custom/<name>
           (default: custom:toy_colors — the tiny bundled synthetic set)

Results are honest: they are whatever this machine actually measured on that
dataset. The UI labels them with the dataset name. Keep in sync with
frontend/src/lib/tools.ts PRESET_MODELS (they are duplicated here so the
benchmark needs zero frontend tooling).
"""
import json
import re
import sys
import time
import urllib.request

API = "http://127.0.0.1:8000"
DS = sys.argv[1] if len(sys.argv) > 1 else "custom:toy_colors"

def L(type_, label, **params):
    return {"type": type_, "label": label, "params": params}

def conv(f, k=3, s=1, p=1, **extra):
    return L("conv2d", "Conv2D", filters=f, kernel=k, stride=s, padding=p, **extra)

def relu(): return L("activation", "ReLU", kind="relu")
def bn(): return L("batchnorm", "BatchNorm")
def pool(): return L("maxpool", "MaxPool", size=2, stride=2)
def dense(u): return L("dense", "Dense", units=u)
def flat(): return L("flatten", "Flatten")
def drop(r=0.3): return L("dropout", "Dropout", rate=r)

PRESETS = {
    "starter_cnn":       [conv(32), relu(), pool(), conv(64), relu(), pool(), flat(), dense(128), drop(0.3), dense(10)],
    "vgg_ish":           [conv(64), bn(), relu(), conv(64), bn(), relu(), pool(), conv(128), bn(), relu(), conv(128), bn(), relu(), pool(), flat(), dense(256), drop(0.4), dense(10)],
    "double_conv_stack": [conv(32), bn(), relu(), conv(32), bn(), relu(), pool(), conv(64), bn(), relu(), conv(64), bn(), relu(), pool(), flat(), dense(128), dense(10)],
    "deep_cnn":          [conv(32), bn(), relu(), pool(), conv(64), bn(), relu(), pool(), conv(128), bn(), relu(), pool(), flat(), dense(256), relu(), dense(10)],
    "tiny_fast":         [conv(16), relu(), pool(), flat(), dense(64), relu(), dense(10)],
    "bn_heavy":          [conv(32), bn(), relu(), bn(), pool(), conv(64), bn(), relu(), bn(), pool(), flat(), dense(128), bn(), relu(), dense(10)],
    "bottlenecked":      [L("conv2d", "Conv 1×1", filters=32, kernel=1, stride=1, padding=0), bn(), relu(), conv(32), bn(), relu(), L("conv2d", "Conv 1×1", filters=32, kernel=1, stride=1, padding=0), bn(), relu(), pool(), L("conv2d", "Conv 1×1", filters=64, kernel=1, stride=1, padding=0), bn(), relu(), conv(64), bn(), relu(), L("conv2d", "Conv 1×1", filters=64, kernel=1, stride=1, padding=0), bn(), relu(), pool(), flat(), dense(128), dense(10)],
    "depthwise_mobile":  [L("conv2d", "Pointwise 1×1", filters=16, kernel=1, stride=1, padding=0), bn(), relu(), L("conv2d", "Depthwise 3×3", filters=16, kernel=3, stride=1, padding=1, groups=16), bn(), relu(), pool(), L("conv2d", "Pointwise 1×1", filters=32, kernel=1, stride=1, padding=0), bn(), relu(), L("conv2d", "Depthwise 3×3", filters=32, kernel=3, stride=1, padding=1, groups=32), bn(), relu(), pool(), flat(), dense(10)],
    "mlp_classic":       [flat(), dense(256), relu(), dense(128), relu(), drop(0.3), dense(10)],
    "resnet_mini":       [conv(16), relu(), L("resblock", "Residual Block", filters=32, stride=1), L("resblock", "Residual Block", filters=64, stride=2), flat(), dense(128), drop(0.3), dense(10)],
}

results = []
for pid, layers in PRESETS.items():
    body = {"layers": layers,
            "settings": {"dataset": DS, "epochs": 1, "batchSize": 8,
                         "learningRate": 0.001, "optimizer": "adam"}}
    t0 = time.time()
    req = urllib.request.Request(f"{API}/api/train", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    final = {}
    params = None
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for line in resp.read().decode().splitlines():
                if not line.strip():
                    continue
                msg = json.loads(line)
                if msg.get("type") == "epoch":
                    final = msg["point"]
                m = re.search(r"Model built: ([\d,]+) parameters", str(msg))
                if m:
                    params = int(m.group(1).replace(",", ""))
    except Exception as e:
        print(f"  {pid}: FAILED — {e}")
        continue
    secs = round(time.time() - t0, 1)
    entry = {"id": pid, "dataset": DS, "epochs": 1, "seconds": secs,
             "trainAccuracy": final.get("accuracy"), "valAccuracy": final.get("valAccuracy"),
             "params": params}
    results.append(entry)
    print(f"  {pid}: val={entry['valAccuracy']} params={params} ({secs}s)")

out = {"results": results,
       "note": f"Measured on {DS}, 1 epoch each, this machine. Small/synthetic data — treat absolute numbers as a sanity signal, not a leaderboard."}
dest = "backend/data/preset_results.json"
with open(dest, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nWrote {dest} with {len(results)} results.")
