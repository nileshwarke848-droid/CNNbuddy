# Groups at a Billion — the honest architecture

**Status: reference library + design.** This is not a running group chat, and it cannot become one inside CNNbuddy. It exists so that the algorithms and the math are real instead of hand-waved — and so the "why" is written down next to the code.

The user-facing pitch — "a WhatsApp-like thing where you can create groups and join ones; groups can go as large as millions to billions, just for safety" — decomposes into: **create/join semantics**, **delivery fanout**, **membership storage/replication**, **abuse safety**, and a **capacity budget**. Below is what each takes at each order of magnitude, and where the wall is.

## 1. The wall, first (so the rest makes sense)

A 1e9-member bidirectional chat is not expensive, it is **impossible**: one 200-byte message to a billion members is **200 GB of deliveries**; at one message per minute that is ~28 Tbps sustained. WhatsApp themselves cap groups at ~1,024 members, Telegram at ~200,000 (supergroups) — and those are broadcast-leaning at the top end, not everyone talking at once.

The resolution used by every real system: **large "groups" are broadcasts with a member counter, not conversations.** Everything at scale is fanout, never mesh. The build below is the machinery for that.

## 2. The four algorithms (implemented in `backend/app/group_scale.py`, tested in `backend/tests/test_group_scale.py`)

### 2.1 Fanout tree (`fanout_tree`)
Message sender talks to ≤ F relays (default 8); each relay forwards to ≤ F; depth = `ceil(log_F(n))`. For n = 1e9 and F = 8, depth = **30** — the sender does O(F) work, the network does O(n) deliveries, and the recipients receive exactly once per hop they'd need anyway. The sender-side cost of a global message drops from 1e9 sends to 8.

### 2.2 Consistent hashing (`HashRing`)
Group IDs hash onto a ring with 150 virtual nodes per shard, so `group → shard` assignment survives adding/removing shards with ~1/n key movement (verified: adding the 9th shard to 8 moves < 25% of keys; only the removed shard's keys move on removal). This is how membership/history storage scales horizontally without a global reshuffle.

### 2.3 CRDT observed-remove set (`OrSet`)
Membership as an OR-Set: adds mint unique tags; removes tombstone observed tags; merge is associative/commutative/idempotent. Two datacenters can add and remove members concurrently and **converge without coordination** — this is the only sane way membership works across regions or offline-first clients. Key semantic: `remove` kills only the adds you *saw*.

### 2.4 Join-storm rate limiting (`join_storm_ok`)
Sliding-window guard: max R joins per 60 s per group per ingress source. At billions of registered users, the failure mode is not slowness — it is a melted membership-service and a spam cannon. Rate limits are not optional plumbing here; they are the product.

## 3. Capacity math (run `capacity_plan` yourself)

| members | shards (10k each) | bandwidth per 1 KB msg | E2E | reality |
|---|---|---|---|---|
| 1,000 | 1 | 1 MB | yes (sender keys) | real group chat |
| 200,000 | 20 | 200 MB | borderline | Telegram supergroup territory |
| 1,000,000 | 100 | 1 GB | no | broadcast channel + replies via replies-to-one thread |
| 1,000,000,000 | 100,000 | 1 TB | never | CDN broadcast; "members" = subscribers; editorial moderation |

Formulas (all in `capacity_plan`): `fanout_bytes = members × msgs/s × bytes`; `shards = ceil(members/10_000)`; `app nodes ≥ fanout_bytes ÷ 3.125 GB/s` (25 Gbps per node, optimistic); history storage is stored **once per shard**, not per member.

## 4. Safety at billion scale ("just for safety", taken seriously)

- **Rate limits everywhere**: joins (above), sends/member/minute, admin changes, invites.
- **Abuse**: hash+similarity filters for forwarded scam media, per-shard quarantine lane, strike scoring on phone/device fingerprints (privacy-preserving), hard cap on new-member broadcast power (zero broadcast rights for accounts under N days old — kills spam cannons cold).
- **Moderation economics**: rough rule of thumb — 1 trained moderator per ~50k daily-active *writers* in a civil-service-grade ops org. A 1e9-member group needs channel semantics + machine-first moderation; there is no human team that reads 1e9 people's messages.
- **E2EE honesty**: per-member fanout is O(members) encryptions + O(members) key distribution per rekey. WhatsApp does it with sender keys up to ~1k. Above that, "encrypted" means TLS-in-transit, not E2E. Saying so is not optional if you ship this.
- **Admin segmentation**: a group this size needs ranked roles (owner > moderators > coaches > members) enforced server-side, not client-enforced flags.
- **Legal/abuse**: one jurisdiction's takedown reaching all shards via the same consistent ring; audit log of admin actions; per-region data residency if you ever carry EU users (GDPR applies to the whole stack, including the logs).

## 5. What production would actually require

| Thing | Scale |
|---|---|
| App/fanout servers | thousands of nodes + anycast |
| Media storage | object storage + CDN egress (media, not text, is the real cost) |
| Membership service | OR-Set CRDT over etcd-style consensus per shard |
| Realtime push | per-platform push gateways (FCM/APNs) — this alone is a big org |
| Ops | SRE on-call, abuse queue, compliance, on-call legal |
| Money | media-heavy billion-member broadcast: **$ millions/month**, mostly bandwidth |

This is Meta's / Telegram's infra, not a weekend fork. The algorithms in this repo get you the *data-structure correctness* for free; they do not conjure the fleet.

## 6. Why not in CNNbuddy (and what CNNbuddy does about groups)

CNNbuddy is local-first and offline by design. A live group service contradicts that promise. The honest path inside the app:

- **Phase 1.5–1.6 shipped**: `🧩 Pipe` / `🌐 DDP` exports — LAN groups of machines training one model (see Guide → "What your hardware can build").
- **This document + `backend/app/group_scale.py`**: tested reference algorithms for large groups. Wave 2 connected the *fanout bound* to live transport — `POST_FANOUT_LIMIT = 8` in `backend/app/lan_groups.py` is `fanout_tree`'s default `max_fanout` doing real work — while the ring, hash ring and OrSet remain reference code, not a live membership service.
- **First LAN step now exists — and Wave 2 made propagation real**: opt-in groups can be created/joined by invite code; users can find nearby installs and manually sync, or opt in to automatic direct sync with explicitly saved peers (`backend/app/lan_groups.py`). Auto sync has a 1-minute minimum interval, permits at most 10 saved peers (managed as a list in the group screen, with per-address last success/error), works through due addresses one at a time inside a short time budget, and runs only while the backend is alive. On top of that, Wave 2 added **tail-only sync** (exchanges carry only the entries a peer lacks — the digest finally does its job) and **post-triggered bounded fanout**: a new post or a newly applied message is forwarded immediately to up to 8 saved peers, which forward onward; a node that applies zero new entries does not re-forward, so the epidemic stops itself. Members also exchange **signed capability announcements** (GPU / needs compute / can label — `backend/app/capabilities.py`), which is data for future matchmaking, not a matching service. `scripts/scale_ladder.py` measures this in-process: **simulation, not a rung** —100/100 nodes delivered in ~2.4 s over loopback (3 poll rounds, ~799 syncs, ~650 KB) when this was written; the real rungs are checklist 36–38 (2 PCs → 10 → 100s, each recording setup pain, failure recovery and privacy). Small group messaging/file sharing is not training compute sharing; there is no operated relay, offline delivery, CRDT membership, or internet-scale service — an optional ciphertext-only relay and UDP hole-punching shipped with Wave 1 (`backend/app/relay.py`, `backend/app/transport.py`), unit-tested on local sockets and not yet run across real networks. Group state and file chunks use authenticated encryption at rest with platform-specific key protection.
- **Millions-member design direction**: build a hosted, sharded broadcast/community service with durable membership and message storage, regional fanout workers, queues/retry, moderation/reporting, role and rate-limit enforcement, observability, incident response, and audited admin actions. Use subscriber/broadcast semantics for very large audiences, not a full mesh where every member syncs every other member. Begin with one region and explicit capacity/load tests, then shard by community/region as measured demand grows. This requires operating servers, privacy/legal review, funding, and a staffed safety/operations plan; none of it is implemented or deployed here.
- **Still planned**: cross-computer real-world validation of auto sync, fanout and the punch path (checklist 32/34/36–38), and any hosted service. Internet-scale groups remain out of scope for the current app.

## 7. Adapter gossip capacity (Wave 4 rung 3 — simulation, not a rung)

Large-group fine-tuning does not sync models — it gossips **small signed
adapter artifacts** over the feed the group already syncs (tail-sync
delivers each artifact to each member at most once; bounded fanout at
F=8 spreads them) and merges **low-frequency**. Constant per-step
full-model sync is the WAN wall; this is the documented answer to it.

Run `python3 scripts/lora_ladder.py` to reproduce (defaults: 16 MB
rank-16 adapter, 14,000 MB = 7B fp16 full model, 4 merges/day):

| members | gossip depth | adapter MB/member/day | full-model MB/member/day | savings | constant step-sync wall MB/member/day |
|---:|---:|---:|---:|---:|---:|
| 10 | 2 | 576 | 504,000 | 875× | 140,000,000 |
| 50 | 2 | 3,136 | 2,744,000 | 875× | 140,000,000 |
| 100 | 3 | 6,336 | 5,544,000 | 875× | 140,000,000 |
| 1,000 | 4 | 63,936 | 55,944,000 | 875× | 140,000,000 |

Honest reading of the table (the simulator prints the same rows):

- **875× less bandwidth per cycle** than carrying the full model, and the
  step-sync wall column is the point: syncing a 14 GB model at every
  optimizer step is ~140 TB/member/day — impossible, which is why
  merges are low-frequency and adapters are small.
- **Gossip-ALL is O(n²) network-wide**: at 1,000 members the adapter
  path is still ~62 GB/member/day. This pattern suits **small/medium
  cohorts**; larger groups need selective gossip (only merge-relevant
  artifacts, ring subsets) — design notes, not something a simulation
  can prove.
- The numbers are **arithmetic over stated assumptions** (sizes,
  cadence, fanout), produced by `simulate_adapter_gossip` in
  `backend/app/group_compute_sim.py`. The real rung is **manual
  checklist 42** — a live small-cohort run, where these bytes are
  measured instead of assumed.

## 8. Reading list for the real thing

WhatsApp's design (sender keys, 1024 cap), Telegram MTProto (supergroups, channels), Signal's group protocol (sender keys, 1000 cap), Discord (guild sharding), Hivemind/Petals (volunteer distributed compute + fault tolerance), SWIM gossip for failure detection, and the CRDT OR-Set paper (Shapiro et al., 2011).
