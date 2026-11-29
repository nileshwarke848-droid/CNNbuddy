"""Reference algorithms for internet-scale group management — the three pieces every
real system at that size is built from, plus the safety math. This module is NOT a
live group chat and needs no servers: it is deterministic, dependency-free code you
can read, run and test. See docs/GROUPS_AT_SCALE.md for the honest architecture and
what running this in production would actually take.

The honest ceiling (documented, not negotiable): a 1e9-member *bidirectional chat*
cannot exist — one message would need 1e9 deliveries (~terabytes/second worldwide).
Everything at that scale is a broadcast with membership safety, not a conversation.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, Hashable, Iterable, List, Optional, Tuple


# ── 1) Fanout tree ────────────────────────────────────────────────────────────
def fanout_tree(member_ids: List[Hashable], max_fanout: int = 8) -> Dict[Hashable, Optional[Hashable]]:
    """Assign every member (after the root, index 0) a parent to forward from.

    Returns mapping member -> parent (root's parent is None). Any node may hold at
    most `max_fanout` children, so the tree depth is ceil(log_F(n)) and the *sender*
    only talks to `max_fanout` peers — that is how 1→N fanout avoids O(N) sender work.

    The root is member_ids[0] (the publisher). Order is the caller's choice; use it
    for stable assignment (e.g. sort by join index to keep the tree stable across
    sessions and make diffs minimal when membership changes).
    """
    if not member_ids:
        return {}
    tree: Dict[Hashable, Optional[Hashable]] = {member_ids[0]: None}
    # BFS: each node adopts up to max_fanout children in join order
    queue: List[Hashable] = [member_ids[0]]
    it = iter(member_ids[1:])
    while queue:
        node = queue.pop(0)
        for _ in range(max_fanout):
            try:
                child = next(it)
            except StopIteration:
                return tree
            tree[child] = node
            queue.append(child)
    return tree


def tree_depth(tree: Dict[Hashable, Optional[Hashable]]) -> int:
    """Longest root→leaf path. Expected ≈ ceil(log_F(n))."""
    depth: Dict[Hashable, int] = {}
    for node in tree:
        d, cur = 0, node
        seen = set()
        while tree[cur] is not None:
            if cur in seen:
                raise ValueError("cycle in fanout tree")
            seen.add(cur)
            cur = tree[cur]  # type: ignore[assignment]
            d += 1
        depth[node] = d
    return max(depth.values()) if depth else 0


# ── 2) Consistent hashing (which shard holds which group) ────────────────────
_VNODES = 150  # virtual nodes per shard — smooths out md5's luck

def _h(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)


class HashRing:
    """Consistent-hash ring. Adding/removing a shard moves ~1/n of the keys —
    never a global reshuffle. This is why groups at scale rebalance gracefully."""

    def __init__(self, shards: Iterable[int] = (0,)):
        self._ring: Dict[int, int] = {}
        for s in shards:
            self.add_shard(s)

    def add_shard(self, shard: int) -> None:
        for v in range(_VNODES):
            self._ring[_h(f"shard-{shard}#{v}")] = shard

    def remove_shard(self, shard: int) -> None:
        for v in range(_VNODES):
            self._ring.pop(_h(f"shard-{shard}#{v}"), None)

    def shard_for(self, key: str) -> int:
        if not self._ring:
            raise ValueError("ring is empty")
        h = _h(key)
        candidates = [p for p in self._ring if p >= h]
        pos = min(candidates) if candidates else min(self._ring)
        return self._ring[pos]


def moved_fraction(keys: List[str], old_shards: int, new_shards: int) -> float:
    """Fraction of keys that change shard when going old_shards → new_shards.
    Honest expectation: ≈ 1/max(old,new), never 100%."""
    ring_old, ring_new = HashRing(range(old_shards)), HashRing(range(new_shards))
    moved = sum(1 for k in keys if ring_old.shard_for(k) != ring_new.shard_for(k))
    return moved / max(1, len(keys))


# ── 3) CRDT membership — observed-remove set ──────────────────────────────────
class OrSet:
    """Observed-remove set for membership with no central lock.

    add(v) mints a unique tag; remove(v) tombstones every tag *observed locally*
    for v; merge() keeps tags that survived everywhere. Commutative, associative,
    idempotent — two servers updating concurrently converge without coordination.
    """

    def __init__(self):
        self._adds: Dict[Hashable, set] = {}
        self._removes: Dict[Hashable, set] = {}
        self._counter = 0

    def add(self, value: Hashable) -> int:
        tag = self._next_tag()
        self._adds.setdefault(value, set()).add(tag)
        return tag

    def remove(self, value: Hashable) -> int:
        observed = self._adds.get(value, set())
        if not observed:
            return 0
        self._removes.setdefault(value, set()).update(observed)
        return len(observed)

    def contains(self, value: Hashable) -> bool:
        return len(self._adds.get(value, set()) - self._removes.get(value, set())) > 0

    def values(self) -> List[Hashable]:
        return [v for v in self._adds if self.contains(v)]

    def merge(self, other: "OrSet") -> None:
        for v, tags in other._adds.items():
            self._adds.setdefault(v, set()).update(tags)
        for v, tags in other._removes.items():
            self._removes.setdefault(v, set()).update(tags)

    def _next_tag(self) -> int:
        self._counter += 1
        return (id(self) << 32) | self._counter


# ── 4) Safety: join-storm rate limiting ───────────────────────────────────────
def join_storm_ok(join_timestamps: List[float], now: float, window_s: float = 60.0,
                  max_joins: int = 500) -> Tuple[bool, int]:
    """Sliding-window check: allow at most `max_joins` joins per `window_s` per group
    per ingress source. Returns (allowed, recent_count). At billions-of-users scale,
    this is the difference between a slow group and a melted control plane."""
    recent = sum(1 for t in join_timestamps if 0 <= now - t <= window_s)
    return (recent < max_joins, recent)


# ── 5) Capacity planner — the honest calculator ───────────────────────────────
def capacity_plan(members: int, messages_per_minute: float, avg_message_bytes: int,
                  store_history_days: int = 0, e2e: bool = False) -> dict:
    """Back-of-envelope resource plan for a group of `members`.

    Formulas (assumptions printed in the result):
      fanout bytes/s = members × messages_per_minute/60 × avg_message_bytes
      shards         = ceil(members / 10_000)            # ~10k members per shard
      app nodes      = ceil(fanout_bytes_per_s / (3.125e9))   # 25 Gbps usable per node
      storage/day    = messages_per_day × avg_bytes (stored once per shard, not per member)
    """
    if members < 1:
        raise ValueError("members must be ≥ 1")
    mps = messages_per_minute / 60.0
    fanout_bps = members * mps * avg_message_bytes
    shards = max(1, math.ceil(members / 10_000))
    nodes = max(1, math.ceil(fanout_bps / 3.125e9))
    storage_per_day = messages_per_minute * 60 * 24 * avg_message_bytes if store_history_days else 0
    plan = {
        "members": members,
        "fanout_bytes_per_second": fanout_bps,
        "fanout_gbit_per_second": fanout_bps * 8 / 1e9,
        "suggested_shards": shards,
        "min_app_nodes_at_25gbps": nodes,
        "storage_bytes_per_day": storage_per_day,
        "e2e_practical": e2e and members <= 1000,
        "warnings": [],
    }
    if members > 1_000:
        plan["warnings"].append("E2E per-member fanout is impractical — use sender keys (≤1k) or drop E2E (channels).")
    if members > 200_000:
        plan["warnings"].append("Past ~200k members this is a broadcast channel, not a conversation — members cannot all be notified or reply.")
    if members > 10_000_000:
        plan["warnings"].append("Tens of millions+ requires CDN/edge fanout, dedicated moderation teams and abuse tooling; treat 'billions in one group' as a billboard with sign-up counter, not a group.")
    if e2e and members > 1000:
        plan["warnings"].append("You asked for E2E at this size: key distribution is O(members) per rekey — do not ship it.")
    return plan
