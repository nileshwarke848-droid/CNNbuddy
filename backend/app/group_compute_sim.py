"""Reproducible heterogeneous 1,000-participant scheduler simulation (not a live network)."""
from __future__ import annotations

import random
from typing import Any

from .group_compute import assign_workload, resource_offer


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
