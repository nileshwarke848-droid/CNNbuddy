"""Reproducible heterogeneous 1,000-participant scheduler simulation (not a live network)."""
from __future__ import annotations

import math
import random
from typing import Any

from .group_compute import assign_workload, resource_offer
from .group_scale import fanout_tree


def simulated_population(count: int = 1000, seed: int = 20261130) -> list[dict[str, Any]]:
    if not 1 <= count <= 100_000:
        raise ValueError("Simulation population must be between 1 and 100,000 participants.")
    rng = random.Random(seed)
    population = []
    for index in range(count):
        draw = rng.random()
        if draw < 0.55:
            tier, thread_limit = "low-budget", rng.choice((1, 2))
        elif draw < 0.87:
            tier, thread_limit = "standard", rng.choice((2, 3, 4))
        else:
            tier, thread_limit = "workstation", 4
        gpu = tier == "workstation" and rng.random() < 0.75
        population.append({
            "peer_id": f"pc-{index:04d}",
            "budget_tier": tier,
            "online": rng.random() < 0.42,
            "consented": rng.random() < 0.65,
            # Models the proposed always-on worker, separately from the app window.
            "worker_service_running": rng.random() < 0.60,
            "app_open": rng.random() < 0.45,
            "idle_percent": rng.randint(5, 100),
            "cpu_thread_limit": thread_limit,
            "free_cpu_threads": rng.randint(0, thread_limit),
            "gpu_available": gpu,
            "gpu_enabled": gpu and rng.random() < 0.85,
            "gpu_slots": rng.choice((1, 1, 2)) if gpu else 0,
            "gpu_free_percent": rng.randint(0, 100) if gpu else 0,
            "max_tasks": rng.randint(32, 256) if tier != "low-budget" else rng.randint(8, 64),
        })
    return population


def run_simulation(count: int = 1000, seed: int = 20261130, task_count: int = 2_000) -> dict[str, Any]:
    population = simulated_population(count, seed)
    cpu = assign_workload(population, task_count, gpu_compatible=False)
    gpu_aware = assign_workload(population, task_count, gpu_compatible=True)
    service_closed_window = sum(
        1 for node in population if not node["app_open"]
        and resource_offer(node, gpu_compatible=False) is not None
    )
    low_budget_active = sum(
        1 for node in population if node["budget_tier"] == "low-budget"
        and resource_offer(node, gpu_compatible=False) is not None
    )
    gpu_eligible = sum(
        1 for node in population if node["gpu_available"] and node["gpu_enabled"]
        and resource_offer(node, gpu_compatible=True) is not None
    )
    return {
        "population": count,
        "seed": seed,
        "requested_tasks_per_job": task_count,
        "online": sum(bool(n["online"]) for n in population),
        "consented": sum(bool(n["consented"]) for n in population),
        "service_running": sum(bool(n["worker_service_running"]) for n in population),
        "eligible_cpu_workers": cpu["eligible_workers"],
        "eligible_while_app_window_closed": service_closed_window,
        "eligible_low_budget_workers": low_budget_active,
        "gpu_eligible_workers_for_compatible_job": gpu_eligible,
        "cpu_only_job": {k: cpu[k] for k in ("assigned_tasks", "unassigned_tasks", "eligible_workers")},
        "gpu_compatible_job": {k: gpu_aware[k] for k in ("assigned_tasks", "unassigned_tasks", "eligible_workers")},
        "workers_with_different_allocation_when_gpu_compatible": sum(
            1 for cpu_node, gpu_node in zip(cpu["workers"], gpu_aware["workers"])
            if cpu_node["assigned_tasks"] != gpu_node["assigned_tasks"]
        ),
        "cpu_only_workers": cpu["workers"],
        "gpu_compatible_workers": gpu_aware["workers"],
        "important_limit": "Service-running simulations do not mean CNNbuddy currently runs workers when closed; a consented, signed background service would need separate implementation.",
    }


def simulate_adapter_gossip(count: int = 1000, seed: int = 20261130, *,
                            artifact_mb: float = 16.0,
                            model_mb: float = 14000.0, fanout: int = 8,
                            merges_per_day: int = 4,
                            steps_per_day: int = 10_000) -> dict[str, Any]:
    """Arithmetic for low-frequency adapter gossip vs full-model sync.

    SIMULATION — arithmetic over the stated assumptions (sizes, cadence,
    bounded fanout), not a measured network. Epidemic spread runs over
    the SAME bounded-fanout tree the live feed uses
    (group_scale.fanout_tree, F=fanout): tail-sync delivers each adapter
    artifact to each member at most once, so per-member cycle bytes are
    (members - 1) x artifact size. The full-model columns are the WAN
    wall this pattern exists to avoid: constant per-step sync of the
    whole model is arithmetically impossible, which is why merges are
    low-frequency. Honest limit stated in `note`: gossip-ALL is O(n^2)
    network-wide, so the pattern suits small/medium cohorts until
    selective gossip is designed — the real rung is manual checklist 42.
    """
    if not isinstance(count, int) or isinstance(count, bool) \
            or not 2 <= count <= 100_000:
        raise ValueError("Group size must be a whole number between 2 and "
                         "100,000 members.")
    if isinstance(artifact_mb, bool) or not isinstance(artifact_mb, (int, float)) \
            or not math.isfinite(float(artifact_mb)) or artifact_mb <= 0:
        raise ValueError("artifact_mb must be a finite number greater than 0.")
    if isinstance(model_mb, bool) or not isinstance(model_mb, (int, float)) \
            or not math.isfinite(float(model_mb)) or model_mb <= 0:
        raise ValueError("model_mb must be a finite number greater than 0.")
    if not isinstance(fanout, int) or isinstance(fanout, bool) or fanout < 2:
        raise ValueError("fanout must be a whole number of at least 2.")
    if not isinstance(merges_per_day, int) or isinstance(merges_per_day, bool) \
            or not 1 <= merges_per_day <= 96:
        raise ValueError("merges_per_day must be a whole number between 1 "
                         "and 96 (the cadence is low-frequency by design).")
    if not isinstance(steps_per_day, int) or isinstance(steps_per_day, bool) \
            or steps_per_day < 1:
        raise ValueError("steps_per_day must be a positive whole number.")
    # Population draw for provenance/determinism: same seed, same members.
    simulated_population(count, seed)
    member_ids = list(range(count))
    parents = fanout_tree(member_ids, max_fanout=fanout)
    depth = 0
    for node in member_ids:
        steps, current = 0, parents.get(node)
        while current is not None:
            steps += 1
            current = parents.get(current)
        depth = max(depth, steps)
    others = count - 1
    mb_per_cycle = float(artifact_mb) * others
    mb_per_day = mb_per_cycle * merges_per_day
    full_day = float(model_mb) * others * merges_per_day
    wall_day = float(model_mb) * steps_per_day
    return {
        "members": count,
        "seed": seed,
        "online": count,
        "fanout": fanout,
        "gossip_depth": depth,
        "artifact_mb": float(artifact_mb),
        "merges_per_day": merges_per_day,
        "mb_per_member_per_cycle": mb_per_cycle,
        "mb_per_member_per_day": mb_per_day,
        "full_model_mb_per_member_per_day": full_day,
        "adapter_vs_full_savings_factor": float(model_mb) / float(artifact_mb),
        "constant_step_sync_mb_per_member_per_day": wall_day,
        "note": (
            "SIMULATION — arithmetic over stated assumptions, not a "
            "measured network. Gossip-ALL is O(n^2) network-wide: the "
            "pattern suits small/medium cohorts until selective gossip "
            "is designed. The real rung is manual checklist 42, never "
            "this table."
        ),
    }
