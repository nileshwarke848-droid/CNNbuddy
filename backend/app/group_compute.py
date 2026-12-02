"""Consent-gated, resource-capped task assignment for group-compute prototypes.

This is a scheduler/reference algorithm, not a network worker. Work is expressed as
independent equal-sized tasks (for example, data shards or separate experiments).
The current LAN DDP feature does not call this code and remains CPU-only.
"""
from __future__ import annotations

import heapq
from typing import Any

MAX_CPU_THREADS_PER_PC = 4
MAX_GPU_SLOTS_PER_PC = 2
MAX_TASKS_PER_PC = 10_000


def _safe_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(high, max(low, result))


def resource_offer(offer: dict[str, Any], *, gpu_compatible: bool) -> dict[str, Any] | None:
    """Return an eligible worker's bounded capacity, or None if it must stay idle.

    `worker_service_running` is intentionally separate from `app_open`: a future,
    explicitly installed and user-approved background worker could serve work while
    the window is closed. If that worker/service is not running, the PC is ineligible.
    """
    if not isinstance(offer, dict):
        return None
    if not (offer.get("online") is True and offer.get("consented") is True
            and offer.get("worker_service_running") is True):
        return None
    peer_id = str(offer.get("peer_id", ""))[:100]
    if not peer_id:
        return None
    idle = _safe_int(offer.get("idle_percent"), 0, 0, 100)
    # Pause this volunteer when the owner's machine is already busy.
    if idle < 20:
        return None
    configured_threads = _safe_int(offer.get("cpu_thread_limit"), 1, 1, MAX_CPU_THREADS_PER_PC)
    available_threads = _safe_int(offer.get("free_cpu_threads"), 0, 0, MAX_CPU_THREADS_PER_PC)
    cpu_threads = min(configured_threads, available_threads)
    cpu_capacity = cpu_threads * idle / 100.0
    if idle < 35:
        cpu_capacity *= 0.5  # be extra conservative near the pause threshold

    gpu_slots = 0
    gpu_capacity = 0.0
    if gpu_compatible and offer.get("gpu_enabled") is True and offer.get("gpu_available") is True:
        gpu_slots = _safe_int(offer.get("gpu_slots"), 1, 0, MAX_GPU_SLOTS_PER_PC)
        gpu_free = _safe_int(offer.get("gpu_free_percent"), 0, 0, 100)
        if gpu_free < 20:
            gpu_slots = 0
        gpu_capacity = gpu_slots * gpu_free / 100.0 * 4.0
    capacity = cpu_capacity + gpu_capacity
    if capacity <= 0:
        return None
    return {
        "peer_id": peer_id,
        "capacity": capacity,
        "cpu_threads": cpu_threads if cpu_capacity > 0 else 0,
        "gpu_slots": gpu_slots,
        "app_open": bool(offer.get("app_open", False)),
        "max_tasks": _safe_int(offer.get("max_tasks"), 256, 1, MAX_TASKS_PER_PC),
    }


def assign_workload(offers: list[dict[str, Any]], task_count: int, *, gpu_compatible: bool = False) -> dict[str, Any]:
    """Assign equal-sized independent tasks by weighted-fair virtual finish time.

    A worker gets a share proportional to its *voluntarily offered free capacity*.
    Every worker is capped by its local thread/GPU offer and per-run task budget;
    ineligible, offline, busy, or non-consenting computers receive zero tasks.
    """
    task_count = _safe_int(task_count, 0, 0, 10_000_000)
    eligible: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in offers[:100_000]:
        candidate = resource_offer(raw, gpu_compatible=gpu_compatible)
        if candidate and candidate["peer_id"] not in seen:
            eligible.append(candidate)
            seen.add(candidate["peer_id"])
    eligible.sort(key=lambda x: x["peer_id"])
    assigned = {item["peer_id"]: 0 for item in eligible}
    # Heap key is next virtual finish time, then stable peer id for deterministic ties.
    heap = [((1.0 / item["capacity"]), item["peer_id"], i) for i, item in enumerate(eligible)]
    heapq.heapify(heap)
    for _ in range(task_count):
        if not heap:
            break
        _finish, peer_id, idx = heapq.heappop(heap)
        item = eligible[idx]
        if assigned[peer_id] >= item["max_tasks"]:
            continue
        assigned[peer_id] += 1
        if assigned[peer_id] < item["max_tasks"]:
            heapq.heappush(heap, ((assigned[peer_id] + 1) / item["capacity"], peer_id, idx))
    workers = []
    for item in eligible:
        count = assigned[item["peer_id"]]
        workers.append({**item, "assigned_tasks": count})
    total = sum(assigned.values())
    return {
        "requested_tasks": task_count,
        "assigned_tasks": total,
        "unassigned_tasks": task_count - total,
        "eligible_workers": len(eligible),
        "gpu_compatible_job": bool(gpu_compatible),
        "workers": workers,
        "note": "Assignments are a plan for independent tasks, not proof of faster training. Current LAN DDP does not use this scheduler.",
    }
