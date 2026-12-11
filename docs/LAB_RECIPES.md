# Lab recipes — specialised labs (Wave 4 rung 4)

Three recipes, in order of what this repository can actually run today.
Every number here is a starting point, not a promise; the honest limits
are part of each recipe, not a footnote.

## Recipe 1 — from-scratch small models (runs today)

The end-to-end proof: train a small model across 2–5 computers on a
private LAN and land every round in the group's tamper-proof chain.

1. **Data** — MNIST, Fashion-MNIST or CIFAR-10 (the first version's
   three datasets; each computer downloads its own copy).
2. **Session** — create a shared-training session bound to your group
   (`groupId` is signed into the invite): 2–5 computers, 1–20 epochs,
   batch 2–256, learning rate 1e-5 … 0.1, Adam or SGD, up to 30 layers
   (conv2d, resblock, seblock, dense, pooling, …). CPU-only beta — see
   the limits below.
3. **Each finished session bridges itself**: the saved weights' SHA-256
   and the held-out accuracy become the run's next signed checkpoint
   (created on first use). A member **other than the trainer** then
   spot-checks: `POST /api/lan-training/measure` re-evaluates the
   weights on the held-out split on *their* machine (the model route
   serves the weights bytes over the LAN), and the declared vs measured
   bands decide accept or refuse. Round N+1 cannot build without that
   accept.
4. **Repeat** — same config = same run, next round; a signed close
   seals a round that never comes, stragglers named.

Honest limits: LAN training is a **CPU-only beta**; the coordinated
gradient sync is for machines on one network (constant per-step model
sync over the wide area is the WAN wall — see GROUPS_AT_SCALE §7). This
recipe proves the pipeline, not benchmark accuracy.

## Recipe 2 — scale up honestly

Same pipeline, bigger appetite — within the same honest limits:

- **Model**: conv stacks with resblocks/SE blocks (the layer validator
  counts parameters and refuses shapes that cannot work, e.g. a Dense
  after flatten must read the flattened size).
- **Compute**: more epochs (≤20 per session), more machines (≤5), larger
  batches — all CPU. If the LAN cannot finish it, the answer is a
  smaller model or more patience, not a silent cloud offload.
- **When from-scratch stops being the right tool**: for *specialising*
  a capable model on a group's own data, fine-tune instead (Recipe 3)
  and gossip adapters (GROUPS_AT_SCALE §7) instead of syncing weights.

## Recipe 3 — fine-tune a 4B open-base model (MANUAL — needs GPU + weights this repo cannot fetch)

The flagship path: an open-weights ~4B base model specialised on the
group's curated dataset (Wave 3's consented, hash-pinned files).

1. **Base model**: an open-weights ~4B decoder model of your choice —
   this repository does not ship or download weights; obtain them
   yourself on a machine with a GPU (or several).
2. **Data**: curate from the group's dataset panel — licensed files
   only (license gate + consent receipts already in the feed), dedup,
   train/held-out split; reference the manifest pin by hash in the spec.
3. **Adapters**: train LoRA adapters (rank ≤128, alpha, steps recorded)
   and post them as signed artifacts with parent-hash lineage — genesis
   or a previous merge (the adapters panel). Merge low-frequency; every
   member's plan is byte-identical and the merged output hash is pinned
   (GROUPS_AT_SCALE §7 has the capacity arithmetic and its limits —
   gossip-ALL is O(n²), so selective gossip is the design work for
   large groups).
4. **Checkpoints + spot-checks**: each accepted round lands in the
   chain exactly like Recipe 1; the measurement hook evaluates the
   merged weights on held-out data.
5. **Evaluation**: held-out accuracy/loss per round, compared against
   the previous accepted round (the regression bands in
   `wan_training.spot_check` refuse big drops).

Honest status: this recipe is **documentation of the intended run**, not
a run this sandbox performed — it has no GPU and cannot download a base
model. The real runs are manual gates (checklist 43–45); nothing here
claims a fine-tune happened.

## What none of these recipes do

No price, no wallet, no currency, no payout, no leaderboard — the chain
records what happened and the effort tables record who helped. That is
all it records.
