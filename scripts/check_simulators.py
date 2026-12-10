#!/usr/bin/env python3
"""Parity check: frontend simulateShapes() (TS) must match backend simulate_shapes() (Python)
and the native C++ simulator on a battery of layer stacks. Three implementations, separate on
purpose (browser / training server / native app) — this is the contract that keeps them
honest. CI runs it; run locally with: python3 scripts/check_simulators.py
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from app.shapes import simulate_shapes  # noqa: E402

META = {"mnist": {"in_channels": 1, "input_size": 28}, "cifar10": {"in_channels": 3, "input_size": 32}}

def starter(filters=32):
    return [
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": filters, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "activation", "label": "ReLU", "params": {"kind": "relu"}},
        {"type": "maxpool", "label": "MaxPool", "params": {"size": 2, "stride": 2}},
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 64, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "flatten", "label": "Flatten", "params": {}},
        {"type": "dense", "label": "Dense", "params": {"units": 128}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ]

CASES = [
    ("mnist starter", starter(), "mnist"),
    ("cifar starter wide", starter(48), "cifar10"),
    ("resnet + bn after flat", [
        {"type": "resblock", "label": "Residual Block", "params": {"filters": 16, "stride": 1}},
        {"type": "resblock", "label": "Residual Block", "params": {"filters": 32, "stride": 2}},
        {"type": "flatten", "label": "Flatten", "params": {}},
        {"type": "batchnorm", "label": "BatchNorm", "params": {}},
        {"type": "dropout", "label": "Dropout", "params": {"rate": 0.3}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "mnist"),
    ("avgpool + dropout2d + depthwise", [
        {"type": "conv2d", "label": "Depthwise", "params": {"filters": 16, "kernel": 3, "stride": 1, "padding": 1, "groups": 16}},
        {"type": "dropout2d", "label": "Dropout2D", "params": {"rate": 0.25}},
        {"type": "avgpool", "label": "AvgPool", "params": {"size": 2, "stride": 2}},
        {"type": "dense", "label": "Dense", "params": {"units": 5}},
    ], "cifar10"),
    ("global average pooling + SE", [
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 32, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "activation", "label": "ReLU", "params": {"kind": "relu"}},
        {"type": "seblock", "label": "SE Block", "params": {"reduction": 8}},
        {"type": "maxpool", "label": "MaxPool", "params": {"size": 2, "stride": 2}},
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 64, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "gap", "label": "Global Avg Pool", "params": {}},
        {"type": "dropout", "label": "Dropout", "params": {"rate": 0.3}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "cifar10"),
    ("SE after global pooling", [
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 16, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "gap", "label": "Global Avg Pool", "params": {}},
        {"type": "seblock", "label": "SE Block", "params": {"reduction": 4}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "mnist"),
    ("activation after flatten", [
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 4, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "flatten", "label": "Flatten", "params": {}},
        {"type": "activation", "label": "GELU", "params": {"kind": "gelu"}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "mnist"),
    ("markers and notes are display-only", [
        {"type": "start", "label": "Start", "params": {}},
        {"type": "note", "label": "Note", "params": {"text": "hello"}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
        {"type": "end", "label": "End", "params": {}},
    ], "mnist"),
    # ---- the 2026 block batch: every new shape rule, in both simulators ----
    ("shape batch: pad → bottleneck → grow → shuffle → pool", [
        {"type": "pad", "label": "Pad", "params": {"size": 1, "kind": "reflect"}},
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 16, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "groupnorm", "label": "GroupNorm", "params": {"groups": 4}},
        {"type": "spatialattention", "label": "Spatial Attention", "params": {"kernel": 7}},
        {"type": "bottleneck", "label": "Bottleneck", "params": {"filters": 8, "stride": 2}},
        {"type": "upsample", "label": "Resize", "params": {"scale": 2, "mode": "bilinear"}},
        {"type": "invertedresidual", "label": "Inverted Residual", "params": {"filters": 32, "stride": 1, "expand": 4}},
        {"type": "convtranspose", "label": "Upsample Conv", "params": {"filters": 16, "kernel": 4, "stride": 2, "padding": 1}},
        {"type": "pixelshuffle", "label": "Pixel Shuffle", "params": {"scale": 2}},
        {"type": "adaptivepool", "label": "Pool to size", "params": {"size": 4, "kind": "avg"}},
        {"type": "gaussnoise", "label": "Noise", "params": {"std": 0.05}},
        {"type": "alphadropout", "label": "Alpha Dropout", "params": {"rate": 0.2}},
        {"type": "globalmaxpool", "label": "Global Max Pool", "params": {}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "cifar10"),
    ("picture blocks below a flatten are display-only", [
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 8, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "flatten", "label": "Flatten", "params": {}},
        {"type": "pad", "label": "Pad", "params": {"size": 2, "kind": "zero"}},
        {"type": "upsample", "label": "Resize", "params": {"scale": 2, "mode": "nearest"}},
        {"type": "adaptivepool", "label": "Pool to size", "params": {"size": 4, "kind": "max"}},
        {"type": "globalmaxpool", "label": "Global Max Pool", "params": {}},
        {"type": "groupnorm", "label": "GroupNorm", "params": {"groups": 1}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "mnist"),
    ("pixel shuffle refuses a channel count that does not divide", [
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 6, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "pixelshuffle", "label": "Pixel Shuffle", "params": {"scale": 2}},
        {"type": "globalmaxpool", "label": "Global Max Pool", "params": {}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "cifar10"),
    ("shrink, pool to a size, then decide", [
        {"type": "conv2d", "label": "Conv2D", "params": {"filters": 24, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "upsample", "label": "Resize", "params": {"scale": 0.5, "mode": "bilinear"}},
        {"type": "adaptivepool", "label": "Pool to size", "params": {"size": 7, "kind": "avg"}},
        {"type": "gap", "label": "Global Avg Pool", "params": {}},
        {"type": "dropout", "label": "Dropout", "params": {"rate": 0.3}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "cifar10"),
    ("pure MLP", [
        {"type": "dense", "label": "Dense", "params": {"units": 256}},
        {"type": "activation", "label": "ReLU", "params": {"kind": "relu"}},
        {"type": "dense", "label": "Dense", "params": {"units": 10}},
    ], "mnist"),
]

def run_cpp(cases_payload):
    """Run the native C++ simulator; None when the binary has not been built."""
    binary = os.path.join(ROOT, "native", "build", "cnnbuddy")
    if not os.path.exists(binary):
        print("  SKIP C++ leg (native/build/cnnbuddy missing — make -C native/core all)")
        return None
    proc = subprocess.run(
        [binary],
        input=json.dumps({"op": "simulate-cases", "cases": cases_payload}, ensure_ascii=False),
        check=True, capture_output=True, text=True,
    )
    return json.loads(proc.stdout)


def main():
    cases_payload = [{"layers": layers, "meta": META[meta_key]} for _n, layers, meta_key in CASES]
    expected = [simulate_shapes(layers, META[meta_key]["in_channels"], META[meta_key]["input_size"])
                for _n, layers, meta_key in CASES]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump({"cases": cases_payload}, f, ensure_ascii=False)
        cases_file = f.name
    tmpjs = os.path.join(tempfile.gettempdir(), "cnnbuddy_simulate_cli.cjs")
    frontend = os.path.join(ROOT, "frontend")
    esbuild = ["npx", "esbuild", "scripts/simulate-cli.ts", "--bundle", "--platform=node",
               "--format=cjs", f"--outfile={tmpjs}", "--loader:.ts=ts", "--log-level=error"]
    try:
        subprocess.run(esbuild, cwd=frontend, check=True)
        proc = subprocess.run(["node", tmpjs, cases_file], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print("simulator parity harness failed to run:", e)
        sys.exit(2)
    finally:
        try: os.unlink(cases_file)
        except OSError: pass
    actual_ts = json.loads(proc.stdout)
    actual_cpp = run_cpp(cases_payload)

    failures = 0
    for idx, (name, _l, _m) in enumerate(CASES):
        exp = expected[idx]
        act_ts = actual_ts[idx]
        bad = []
        if exp != act_ts:
            bad.append(("ts", exp, act_ts))
        if actual_cpp is not None and exp != actual_cpp[idx]:
            bad.append(("cpp", exp, actual_cpp[idx]))
        if not bad:
            print(f"  ok  {name}")
            continue
        failures += 1
        print(f"  FAIL {name}")
        for leg, e, a in bad:
            for i, (ev, av) in enumerate(zip(e, a)):
                if ev != av:
                    print(f"    layer {i} ({ev.get('type')} vs {av.get('type')}) [{leg}]:")
                    print(f"      python: {ev}")
                    print(f"      {leg}:     {av}")
            if len(e) != len(a):
                print(f"    length mismatch: python {len(e)} vs {leg} {len(a)}")
    if failures:
        print(f"\n{failures}/{len(CASES)} simulator cases out of sync — update ALL simulators.")
        sys.exit(1)
    legs = "TS, Python, C++" if actual_cpp is not None else "TS and Python (C++ skipped)"
    print(f"\nsimulators in sync across {len(CASES)} cases ({legs})")

if __name__ == "__main__":
    main()
