#!/usr/bin/env python3
"""Run the deterministic 1,000-PC group-compute scheduling simulation."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from app.group_compute_sim import run_simulation  # noqa: E402


def main():
    result = run_simulation(count=1000, seed=20261130, task_count=2_000)
    public = {key: value for key, value in result.items() if not key.endswith("_workers")}
    print(json.dumps(public, indent=2))
    for key, label in (("cpu_only_workers", "CPU-only"), ("gpu_compatible_workers", "GPU-compatible")):
        used = [worker for worker in result[key] if worker["assigned_tasks"]]
        top = sorted(used, key=lambda worker: (-worker["assigned_tasks"], worker["peer_id"]))[:8]
        print(f"\n{label}: {len(used)} workers received tasks; top allocations (peer: tasks):")
        print(", ".join(f"{item['peer_id']}:{item['assigned_tasks']}" for item in top) or "none")


if __name__ == "__main__":
    main()
