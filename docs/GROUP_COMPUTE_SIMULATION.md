# Group-compute scheduler prototype and simulation

**Status: simulated scheduler only. It does not connect PCs or run real training work.**

Run the repeatable scenario from the repository root:

```bash
python scripts/simulate_group_compute.py
```

The simulation creates 1,000 heterogeneous PC profiles with different online/consent/worker states, idle CPU, user-set CPU caps, per-run task budgets, low-budget hardware, and optional GPUs. Seed `20261130` makes the same input profiles and allocation repeat on each run. It schedules equal-sized independent tasks twice: once for a CPU-only task, then for a hypothetical GPU-compatible task.

## Allocation rules

1. A PC is eligible only when it is online, the owner has explicitly consented, and its opted-in worker service is running. The app window being open is not required by the scheduler; an actual background service would still have to be installed, running, and approved.
2. A PC with less than 20% reported idle capacity gets no work. CPU capacity uses the lesser of the owner's configured thread limit (at most four) and their currently free threads, weighted by reported idle percentage. Below 35% idle, CPU capacity is halved as an extra conservative step.
3. GPU capacity is considered only for a GPU-compatible task, and only if the owner enabled it, the GPU is available, and at least 20% GPU headroom is offered. The prototype uses four CPU-capacity units per fully free GPU slot as a scheduling weight; this is a simulation assumption, not a benchmark.
4. A weighted virtual-finish-time queue assigns each next task to the eligible PC with the lowest assigned-work/capacity ratio. Ties are deterministic. Each PC also has a user-offered maximum task count. If that budget is reached, tasks stay unassigned rather than exceeding the offer.
5. The scheduler reports a plan, not a speed promise. It assumes independent, equal-sized tasks and does not model network delay, failures, thermal behavior, privacy-sensitive data placement, or result verification.

## Deterministic 1,000-PC run

With 2,000 requested tasks and seed `20261130`, the current simulation creates 434 online PCs, 663 with consent, and 562 with the hypothetical worker running. Intersections and conservative resource filters leave 85 eligible PCs. Of those, 48 have their simulated app window closed but a worker service running. Eight have eligible GPUs for the GPU-compatible hypothetical. All 2,000 tasks are placed within the offered per-PC caps; the GPU-compatible plan changes the allocation for 73 PCs.

These figures are generated from synthetic profiles, not real user telemetry or hardware measurements. They demonstrate the scheduler's decisions, not that 1,000 real machines will join or finish faster.

## Four-PC checks

The automated tests use a four-PC group containing a low-end one-thread PC, a two-thread PC, a GPU-equipped PC, and a PC with its window closed but worker service running. They verify that more offered free capacity receives a larger share, CPU-only tasks do not claim GPU capacity, compatible tasks may use the opted-in GPU offer, and all per-machine limits are respected. Additional tests ensure busy, offline, unconsenting, or stopped-service PCs receive no work.

## What must happen before real background or GPU sharing

The current LAN training beta is a separate CPU-only, consent-based DDP implementation with a maximum of five nodes. It does not use this scheduler, automatically redistribute unequal work, or run when CNNbuddy is closed. A real Windows background worker would need a clearly named opt-in installer/service, a visible pause/stop control, persisted per-device limits, automatic pause when the computer becomes busy or unplugged, signed job validation, network-failure recovery, and security review. GPU-aware training needs compatible model code, hardware/vendor testing, memory limits, and verification against the CPU result. Do not advertise either capability as available until implemented and exercised on real computers.
