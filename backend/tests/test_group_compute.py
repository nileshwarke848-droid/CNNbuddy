from app.group_compute import assign_workload, resource_offer
from app.group_compute_sim import run_simulation


def _offer(peer, **overrides):
    value = {
        "peer_id": peer, "online": True, "consented": True,
        "worker_service_running": True, "app_open": True,
        "idle_percent": 100, "cpu_thread_limit": 4,
        "free_cpu_threads": 4, "max_tasks": 1000,
        "gpu_available": False, "gpu_enabled": False,
    }
    value.update(overrides)
    return value


def test_four_pc_group_assigns_by_voluntary_free_capacity_and_caps_local_usage():
    offers = [
        _offer("low-end", cpu_thread_limit=1, free_cpu_threads=1, max_tasks=100),
        _offer("mid", cpu_thread_limit=2, free_cpu_threads=2, max_tasks=100),
        _offer("gpu", gpu_available=True, gpu_enabled=True, gpu_slots=1, gpu_free_percent=100),
        _offer("closed-window", app_open=False, cpu_thread_limit=2, free_cpu_threads=2),
    ]
    cpu = assign_workload(offers, 100, gpu_compatible=False)
    gpu = assign_workload(offers, 100, gpu_compatible=True)
    assert cpu["assigned_tasks"] == 100
    assert gpu["assigned_tasks"] == 100
    by_peer = {worker["peer_id"]: worker for worker in cpu["workers"]}
    assert by_peer["closed-window"]["assigned_tasks"] > 0  # service, consent and online still required
    assert by_peer["low-end"]["cpu_threads"] == 1
    assert by_peer["gpu"]["gpu_slots"] == 0  # current CPU-only job
    gpu_by_peer = {worker["peer_id"]: worker for worker in gpu["workers"]}
    assert gpu_by_peer["gpu"]["gpu_slots"] == 1
    assert gpu_by_peer["gpu"]["assigned_tasks"] > by_peer["gpu"]["assigned_tasks"]
    assert by_peer["mid"]["assigned_tasks"] >= by_peer["low-end"]["assigned_tasks"]


def test_exhausted_volunteer_budgets_leave_work_unassigned_instead_of_overloading():
    result = assign_workload([
        _offer("a", max_tasks=1),
        _offer("b", max_tasks=1),
    ], 5)
    assert result["assigned_tasks"] == 2
    assert result["unassigned_tasks"] == 3
    assert all(worker["assigned_tasks"] <= 1 for worker in result["workers"])


def test_busy_offline_unconsented_or_missing_service_nodes_receive_no_work():
    offers = [
        _offer("offline", online=False),
        _offer("no-consent", consented=False),
        _offer("service-stopped", worker_service_running=False),
        _offer("busy", idle_percent=10),
        _offer("zero-cpu", free_cpu_threads=0),
    ]
    assert all(resource_offer(node, gpu_compatible=True) is None for node in offers)
    result = assign_workload(offers, 10)
    assert result["eligible_workers"] == 0
    assert result["assigned_tasks"] == 0
    assert result["unassigned_tasks"] == 10


def test_reproducible_heterogeneous_simulation_of_1000_people():
    result = run_simulation(count=1000, seed=20261130, task_count=2_000)
    again = run_simulation(count=1000, seed=20261130, task_count=2_000)
    assert result["population"] == 1000
    assert result["eligible_cpu_workers"] > 0
    assert result["eligible_low_budget_workers"] > 0
    assert result["eligible_while_app_window_closed"] > 0
    assert result["gpu_eligible_workers_for_compatible_job"] > 0
    assert result["cpu_only_job"]["assigned_tasks"] + result["cpu_only_job"]["unassigned_tasks"] == 2_000
    assert result["gpu_compatible_job"]["assigned_tasks"] + result["gpu_compatible_job"]["unassigned_tasks"] == 2_000
    assert result["cpu_only_workers"] == again["cpu_only_workers"]
    assert result["gpu_compatible_workers"] == again["gpu_compatible_workers"]
    for worker in result["cpu_only_workers"] + result["gpu_compatible_workers"]:
        assert worker["cpu_threads"] <= 4
        assert worker["gpu_slots"] <= 2
        assert worker["assigned_tasks"] <= worker["max_tasks"]
