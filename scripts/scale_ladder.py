#!/usr/bin/env python3
"""Scale ladder — an in-process SIMULATION of group propagation.

    python3 scripts/scale_ladder.py               # nodes 10 and 50
    python3 scripts/scale_ladder.py --nodes 10,50,100

WHAT THIS IS: N group stores on THIS machine, each behind its own local
exchange endpoint, wired with saved peers (one backbone edge plus random
shortcuts, bounded by POST_FANOUT_LIMIT), one post at node 0, measured until
every node has it. It exercises the real code paths — tail-only sync,
post-triggered fanout, signed feeds, verification.

WHAT THIS IS NOT: it is **not a rung of the honesty ladder**. One machine,
one IP, loopback latency and a patched receive rate-limiter (localhost
cannot separate peers by remote address) say nothing about setup pain,
failure recovery or privacy on real networks. The real rungs are manual
checklist items 36 (two real PCs), 37 (ten) and 38 (hundreds) — nothing is
called "at scale" until one of those passes and its numbers are written down.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.lan_groups import POST_FANOUT_LIMIT, LanGroupStore  # noqa: E402


def _serve(store, group_id, counters):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            try:
                result = store.receive_exchange(
                    group_id, body.get("envelope"),
                    timestamp=self.headers.get("X-CNNbuddy-Time", ""),
                    nonce=self.headers.get("X-CNNbuddy-Nonce", ""),
                    source=self.client_address[0])
                payload = json.dumps(result).encode()
                self.send_response(200)
                counters["bytes"] += len(raw) + len(payload)
                counters["requests"] += 1
            except ValueError as exc:
                payload = json.dumps({"detail": str(exc)}).encode()
                self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def build_lattice(n: int, root: Path):
    """n stores, one group, saved peers = backbone (i-1 -> i) + random
    shortcuts, each bounded by POST_FANOUT_LIMIT. Deterministic (seed = n)."""
    stores = [LanGroupStore(str(root / f"node{i}.json")) for i in range(n)]
    invite = stores[0].create_group("Ladder")
    for store in stores[1:]:
        store.join_group(invite["inviteCode"])
    group_id = invite["id"]

    counters = {"bytes": 0, "requests": 0}
    servers, urls = [], []
    for store in stores:
        server, url = _serve(store, group_id, counters)
        servers.append(server)
        urls.append(url)

    rng = random.Random(n)   # reproducible topology per size
    for i, store in enumerate(stores):
        peers = []
        if i > 0:
            peers.append(urls[i - 1])                    # backbone: 0 reaches all
        candidates = [u for index, u in enumerate(urls)
                      if index != i and u not in peers]
        peers.extend(rng.sample(candidates,
                                min(POST_FANOUT_LIMIT - 1, len(candidates))))
        # localhost cannot separate peers by IP, so the per-address receive
        # rate limit would trip across a shared 127.0.0.1 — disable it here
        # (real deployments keep it; this sim measures propagation, not abuse).
        store._check_rate = lambda *args, **kwargs: None
        store.configure_auto_sync(group_id, True, peers)

    sync_calls = {"count": 0, "sent": 0}
    for store in stores:
        original = store.sync_with_peer

        def counted(group_id_, peer_url, _original=original, _sink=sync_calls):
            _sink["count"] += 1
            result = _original(group_id_, peer_url)
            _sink["sent"] += int(result.get("sent", 0))
            return result

        store.sync_with_peer = counted
    return stores, servers, group_id, counters, sync_calls


def run_ladder(n: int, workdir: Path, timeout: float = 60.0) -> dict:
    root = workdir / f"n{n}"
    root.mkdir(parents=True, exist_ok=True)
    stores, servers, group_id, counters, sync_calls = build_lattice(n, root)
    try:
        started = time.monotonic()
        stores[0].post_message(group_id, f"ladder probe at n={n}")
        deadline = started + timeout
        round_index = 0
        first_seen: dict[int, int] = {}
        while time.monotonic() < deadline:
            for index, store in enumerate(stores):
                if index not in first_seen and any(
                        m["text"] == f"ladder probe at n={n}"
                        for m in store.messages(group_id)):
                    first_seen[index] = round_index
            if len(first_seen) == n:
                break
            round_index += 1
            time.sleep(0.1)
        for store in stores:
            store.drain_fanout(timeout=10.0)
        wall_ms = round((time.monotonic() - started) * 1000, 1)
        return {
            "label": "SIMULATION — not a rung",
            "nodes": n,
            "delivered": f"{len(first_seen)}/{n}",
            "wall_ms": wall_ms,
            "poll_rounds": round_index + 1,   # ~= hop depth at 100ms granularity
            "sync_calls": sync_calls["count"],
            "entries_sent": sync_calls["sent"],
            "bytes_on_wire": counters["bytes"],
            "complete": len(first_seen) == n,
        }
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="SIMULATED scale ladder (not a rung)")
    parser.add_argument("--nodes", default="10,50",
                        help="comma-separated sizes (default: 10,50)")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds to wait for full delivery per size")
    args = parser.parse_args()
    sizes = [int(part) for part in args.nodes.split(",") if part.strip()]

    print("SIMULATION on one machine — loopback, patched receive rate limit.")
    print("Not a rung: real rungs are checklist 36 (2 PCs), 37 (10), 38 (100s).\n")
    results = []
    workdir = Path(tempfile.mkdtemp(prefix="scale-ladder-"))
    try:
        for n in sizes:
            result = run_ladder(n, workdir, timeout=args.timeout)
            results.append(result)
            print(json.dumps(result))
            if not result["complete"]:
                print(f"  !! n={n} did NOT reach every node within "
                      f"{args.timeout}s", file=sys.stderr)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    ok = all(result["complete"] for result in results)
    print("\n" + ("all sizes converged" if ok else "INCOMPLETE delivery — see above"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
