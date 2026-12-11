#!/usr/bin/env python3
"""Adapter-gossip capacity ladder — SIMULATION, not a rung.

Prints the low-frequency adapter-gossip arithmetic next to the
full-model-sync baseline for several group sizes. The real rung is
manual checklist 42 (live small-cohort), never this table.

Usage: python3 scripts/lora_ladder.py [--members 10,50,100,1000]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.group_compute_sim import simulate_adapter_gossip  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", default="10,50,100,1000",
                        help="comma-separated group sizes to simulate")
    parser.add_argument("--artifact-mb", type=float, default=16.0,
                        help="adapter artifact size in MB (default 16)")
    parser.add_argument("--model-mb", type=float, default=14000.0,
                        help="full fine-tuned model size in MB (default 14000 = 7B fp16)")
    parser.add_argument("--merges-per-day", type=int, default=4,
                        help="low-frequency merge cadence (default 4 = every 6h)")
    args = parser.parse_args()

    sizes = [int(value) for value in args.members.split(",") if value.strip()]
    print("Adapter gossip vs full-model sync — SIMULATION "
          "(arithmetic over stated assumptions; real rung = checklist 42)")
    print(f"artifact={args.artifact_mb:g} MB  model={args.model_mb:g} MB  "
          f"merges/day={args.merges_per_day}  fanout=8")
    header = (f"{'members':>8} {'depth':>6} {'MB/member/cycle':>17} "
              f"{'adapter MB/day':>15} {'full MB/day':>13} {'savings':>9} "
              f"{'step-sync wall MB/day':>22}")
    print(header)
    print("-" * len(header))
    for size in sizes:
        row = simulate_adapter_gossip(
            size, artifact_mb=args.artifact_mb, model_mb=args.model_mb,
            merges_per_day=args.merges_per_day)
        print(f"{row['members']:>8} {row['gossip_depth']:>6} "
              f"{row['mb_per_member_per_cycle']:>17} "
              f"{row['mb_per_member_per_day']:>15} "
              f"{row['full_model_mb_per_member_per_day']:>13} "
              f"{row['adapter_vs_full_savings_factor']:>9} "
              f"{row['constant_step_sync_mb_per_member_per_day']:>22}")
    print()
    print("Reading the wall column: constant per-step full-model sync is the "
          "WAN wall — it is why merges are low-frequency and adapters are "
          "small. Note the honest limit too: gossip-ALL is O(n²) network-wide, "
          "so this pattern suits small/medium cohorts; larger groups need "
          "selective gossip (merge-relevant subsets), which is design, not "
          "something this simulation proves.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
