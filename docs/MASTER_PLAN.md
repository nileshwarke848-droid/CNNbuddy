# CNNbuddy master plan — waves & product development vision

**Status:** living plan, written 2026-12-08. This is a proposal and roadmap, not a
claim that these features exist. What is true today lives in
[WHAT_IT_CAN_DO.md](./WHAT_IT_CAN_DO.md) and [WHATS_MISSING.md](./WHATS_MISSING.md).
The pricing/gates detail lives in [PRODUCT_VISION.md](./PRODUCT_VISION.md); this file
is the wave map that ties the north star to the build order.

---

## The north star (the main objective)

CNNbuddy becomes a **local-first platform for groups of people who build AI
together**:

- **Groups are WhatsApp-like and username-only** — no phone numbers, no central user
  database; identity is a keypair, chats are end-to-end encrypted, history is signed
  and tamper-evident.
- **A group is a small AI lab.** Members pool **data collectively** (consented,
  signed, hash-pinned) and share **compute collectively** (their own GPUs, no cloud
  required) to train **specialised AI models** — starting from a learner's first
  fine-tune and progressing to professionals building domain specialists.
- **Flagship example:** a **4B-parameter model that only does rocket science**,
  trained on real data its group collected — the template for "specialised small AI
  that grows into big specialised intelligence".
- **User progression:** learner → professional → small AI lab → bigger specialised lab.
- **Tamper-proof by construction** — the standing requirement (see the cross-cutting
  section below).

Honest framing, kept from the existing docs: 10,000 members is not 10,000 computers
of power ([GROUPS_AT_SCALE.md](./GROUPS_AT_SCALE.md)), constant-update training over
ordinary internet is the hard wall, and NAT + moderation are the two walls of any P2P
system ([P2P_GOSSIP_MESSAGES.md](./P2P_GOSSIP_MESSAGES.md)). This plan climbs those
walls in rungs — each rung proven before the next is promised.

---

## Product development vision (what CNNbuddy grows into)

1. **Local-first, always.** Everything runs on the member's machine by default;
   nothing leaves without an explicit choice. The only hosted piece is a tiny
   optional relay for offline message delivery — that is what the paid tier funds,
   together with the app, updates and support.
2. **Two starting areas** (from [PRODUCT_VISION.md](./PRODUCT_VISION.md)):
   **Small–Mid Models** (build and train practical models on your own computer —
   pictures today, tables done in code, text/audio later) and **LLMs & Agents**
   (future; always split honestly into "use an existing model" vs "train from the
   beginning").
3. **A guided journey, not a feature dump:** pick what you want the AI to do →
   bring your examples → CNNbuddy guides you to the model and training method.
4. **Groups as the multiplier:** chats to gather people, collective data to fuel
   models, shared compute to train them, provenance so anyone can verify what was
   trained on what.
5. **Three audience tiers** served by the same ladder:
   - **Learners** — guided templates, first training runs, first group jobs.
   - **Professionals** — real fine-tunes, real datasets, reports and exports they
     can hand to a boss/client/examiner.
   - **Small AI labs** — the Wave-4 rungs: curated group data + shared GPUs +
     specialised model training (rocket science is the worked example).
6. **The sellable claim** (unchanged from PRODUCT_VISION): *"point it at your own
   files and get answers, on your own computer, without uploading anything"* — plus
   the group version: *"pool your data and your GPUs with people you trust and train
   a model none of you could train alone."*
7. **Before anyone pays** — the stage-3 gates stay mandatory: installer proven on a
   real Windows PC, code signing, automatic updates, licence clarity, merchant-of-
   record payments, live website. Pricing is deliberately not written into the
   docs yet (owner, 2026-12-08: add pricing when it is set for real).

---

## Wave overview

| Wave | Name | Depends on | Status |
|---|---|---|---|
| 0 | Close-outs (2c remainder + honesty fixes) | — | **built 2026-12-08 — all five items in code + docs (real-machine passes = checklist 29/30/31)** |
| 1 | Identity & username-only chats | — | **built 2026-12-08 — all seven items in code + docs (414 backend tests; open manual gates = checklist 34/35)** |
| 2 | Groups at scale (reference → live) | Wave 1 | **built 2026-12-10 — all four items in code + docs (434 tests; ladder simulation recorded); open manual gates = checklist 34/35/36/37/38** |
| 3 | Collective data | Wave 1 | **built 2026-12-10 — all four items in code + docs (460 tests; dataset route smoke 17/17); open manual gate = checklist 39 (earlier waves keep 34/35/36–38)** |
| 4 | Compute-sharing ladder (4 rungs) | Waves 2–3 | **rungs 1–2 built 2026-12-10 (482 tests); open manual gates = checklists 40/41 (earlier waves keep 34/35/36–39); rungs 3–4 planned** |
| 5 | Product & packaging | Waves 1–4 | planned |

Order decision (2026-12-08): **chats first, then data, then compute.**

---

## Wave 0 — close-outs (approved scope)

Small, fully testable in this sandbox, no torch/Windows needed:

1. **Spreadsheet code export** ✅ *built 2026-12-08 (contract-tested; real-torch run = checklist item 30)* — a trained table model becomes one runnable Python
   (PyTorch) file: CSV recipe baked in (answer column, category-vs-number, word
   lists ≤40, training-row scaling factors), canvas Dense-stack as real code, train
   + label-new-rows modes. Same honesty contract as picture exports: refuse loudly,
   never emit silently-wrong code. Contract tests in the style of
   `frontend/scripts/quick-export-check.ts`.
2. **.xlsx reader** ✅ *built 2026-12-08 (stdlib first-sheet converter,14 tests; real-Excel pass = checklist item 29)* — stdlib-only (`zipfile` + `xml.etree`), first sheet, shared
   strings, number/text cells; same caps as CSV (64 MB / 100k rows); honest
   refusals for encrypted/macro workbooks; tests build their own fixture.
   *(Removes the ".xlsx is not read" line from the FAQ.)*
3. **Three language bugs** ✅ *fixed 2026-12-08, pinned by tests*
   ([ADVISORY_TEXT_AND_LEXICONS.md](./ADVISORY_TEXT_AND_LEXICONS.md)): Unicode-aware
   tokenizer for Knowledge Pack (Devanagari whole), one shared Unicode `slugify()`
   for spreadsheet/dataset/ONNX names, stopword lists for English + Spanish +
   Hindi/Sanskrit with sources recorded in the file.
4. **Knowledge-Pack encryption at rest** ✅ *built 2026-12-08* — `knowledge_pack.json`
   is encrypted (AES-GCM via `backend/app/local_storage_crypto.py`); Windows protects the key with DPAPI and other platforms store it in an
   owner-only `.key` beside the pack; plaintext packs migrate on first open;
   wrong-key/tamper/missing-key tests refuse without rewriting the file
   ([WHATS_MISSING.md](./WHATS_MISSING.md) #15 updated).
5. **Docs in step** ✅ *done with each item: PRODUCT_VISION 2c row, FAQ strings
   (export/xlsx/encryption), WHATS_MISSING #15/#16b/#20 + verification table,
   MANUAL_TEST_CHECKLIST items 29–31, ADVISORY fix notes, docs/README index.*

**Explicitly removed:** the printable one-page report (decision 2026-12-08 — user
answer "do not make report").

---

## Wave 1 — identity & username-only chats (the social layer)

Everything later rides on this. Build style: protocol logic unit-tested in-sandbox
exactly like `p2p.py`/`lan_groups.py` are today; **live multi-machine tests are
declared gates** in MANUAL_TEST_CHECKLIST, never claimed before they run.

1. **Identity core** ✅ *built 2026-12-08 (23 tests)* (`backend/app/identity.py`) — account = Ed25519 keypair stored
   encrypted at rest (same `local_storage_crypto` machinery); a username is a
   **signed claim** on that key (portable, verifiable standalone). First-seen wins:
   a name claimed by two keys keeps its first owner and the second gets a
   deterministic rename (`name#xxxx` from the key). No phone, no email, no central
   user database.
2. **Usernames in group messages** ✅ *built 2026-12-08 (5 tests; the identity key becomes the group account key at store open)* — claim entries ride the existing signed,
   hash-chained feed (they sync for free and are covered by the chain's
   signatures); `messages()` resolves authors to verified display names; a claim
   that fails verification or conflicts with the chain author is ignored, not
   trusted. Groups predating claims fall back to short ids.
3. **Moderation keys + blocklists** ✅ *built 2026-12-08 (7 tests)* — owner/mod-signed ban records inside the feed
   (tamper-evident like everything else); clients hide blocked authors; composes
   with the existing remove-member + invite-rotation flow. Second wall of P2P,
   designed in from day one.
4. **Offline relay** ✅ *built 2026-12-08 (8 tests; `python -m app.relay`)* — signed append-only feeds + a **tiny optional encrypted
   relay** (store-and-forward of ciphertext only; cannot read messages) — the only
   hosted component; this is what the paid tier funds. Client + server both built
   here, unit-tested against a local instance.
5. **Real-internet transport** ✅ *built 2026-12-08 (11 tests; real-network punch = checklist 34 — not claimed)* —
   `backend/app/transport.py` + STUN/rendezvous in `relay.py`: each side discovers its public UDP
   endpoint on the **same port the relay serves HTTP** (STUN listener), publishes a fresh
   HMAC-gated hint, punches with authenticated probes, exchanges signed entries directly (one per
   datagram, ≤1100 bytes, oversized attachments deferred to the relay), and **always** finishes
   with a relay push/pull so loss can't hide anything. `sync_real()` reports `path: "direct"` only
   when the peer's authenticated probe actually arrived — otherwise `"relay"`, no exceptions.
   Unit-tested end-to-end on local sockets; **the run across two real home networks is checklist
   item 34 and stays open until someone performs it.**
6. **Frontend** ✅ *built 2026-12-08 (9 tests + a 16-check live route smoke)* —
   a **username setup screen** in the groups view (create-only, first run; the
   identity becomes the group account key, and stores that already have groups
   refuse adoption with a plain explanation instead of half-applying it),
   **verified display names** in the message list and search (`@name` comes
   from the signed claim registry; a bare machine id appears only when no
   verified claim exists), and per-message **Block** (local view filter — hides
   the author on this computer only, never enters the feed, survives restart,
   undoable from a blocked bar) plus **Report** (a signed `mod_report` entry
   any member may write; only moderators read the inbox through `reports()`;
   reports never render as chat).
7. **Docs in step** ✅ *done 2026-12-08* — FAQ gained a "How do usernames work?"
   entry and its data/Groups answers now name the signed username, local Block,
   moderator-only Report, the optional in-repo relay (nobody operates it), and
   the hole-punch claim boundary; README groups sections match; WHATS_MISSING
   tracked every item as it landed; MANUAL_TEST_CHECKLIST carries the open
   gates (34 = real-network punch, 35 = username screen + message actions).

---

## Wave 2 — groups at scale (reference code → live proof)

Build order (each item unit-tested in-sandbox; the honesty ladder closes the wave):

1. **Tail-only sync — O(delta), not O(feed)** — today every exchange ships the
   whole feed both ways. Make the digest do its job: remember each peer's last
   confirmed digest, send only what they lack (full feed on first contact),
   reply with only what the requester lacks. Same signatures, same
   verification, compatible with old peers (over-sending stays safe because
   feed apply is idempotent). This is the precondition for everything else —
   at 2,000 entries × N members the current protocol is the bottleneck.
2. **Post-triggered bounded fanout** — when a member posts (or receives new
   entries), forward immediately to up to F (default 8, the
   `group_scale.fanout_tree` bound) saved reachable peers instead of waiting
   for the auto-sync interval; those peers forward onward (epidemic).
   Termination is free: a node that applies zero new entries does not
   re-forward. Honest shape: a *single global tree* would need an address for
   every member, and private groups deliberately have none — so the reference
   tree becomes bounded-degree forwarding over the peers you can actually
   reach, with idempotent feed apply making loops impossible.
3. **Capability gossip** — members signed-announce "I have GPU / I need
   compute / I can label" as feed records (latest per author wins, banned
   authors' announcements hidden), queryable per group — the matchmaking layer
   Waves 3–4 consume. Store API + route + a small panel in the group screen.
4. **Honesty ladder + docs in step** ✅ *done 2026-12-10 (434 tests green; ladder = script, not tests)* —
   `scripts/scale_ladder.py` runs N (10/50/100) in-process stores over a wired graph and measures
   delivery, poll rounds, sync calls and bytes: **simulation, never a rung** — measured here:
   10/10 in 0.2 s, 50/50 in 1.1 s, **100/100 in 2.4 s, 3 rounds, ~799 syncs, ~650 KB on loopback**.
   The real rungs stay manual gates — checklist 36 (two real PCs), 37 (ten), 38 (hundreds) — each
   recording setup pain, failure recovery and privacy; nothing is called "at scale" until a rung
   passes. GROUPS_AT_SCALE §6, WHATS_MISSING #1/#23, README and the checklist all close with these
   numbers and their label.

---

## Wave 3 — collective data (the fuel)

**All four items built 2026-12-10** (460 backend tests; dataset route smoke 17/17;
open manual gate = checklist 39). Build order as executed:

1. ✅ consent receipts + pin, 2. ✅ labelling, 3. ✅ quality (flags/scores/materialise/health),
4. ✅ frontend panel + docs.

Original build order (each item unit-tested in-sandbox; docs close the wave):

1. **Consent receipts + hash-pinned dataset** — a contribution = the existing
   signed file receipt (fileId is already the content's SHA-256) **plus** a
   signed consent record naming an allowlisted license and purpose, from the
   same key that shared the file (you cannot consent someone else's data).
   `build_dataset` walks the feed, refuses any file without valid consent,
   re-hashes every byte locally against the signed receipt, and emits a
   content-addressed manifest whose **pin** (SHA-256 over canonical entries,
   the `data/native/ MANIFEST.sha256` discipline) any member can recompute —
   so *nobody, including the group owner, can silently alter the training
   data*: a flipped byte, a forged consent or an edited manifest all fail the
   pin or the signature check. The feed itself is the append-only signed
   provenance ledger; every manifest entry cites the receipt and consent
   entries (author, seq) it stands on.
2. **Labeling at group scale** — annotation tasks as signed feed records
   (task id = hash of file + label space + question), volunteers post signed
   choices (latest per author wins), and the tally is recomputed identically
   by every member from the same chain — verification is not a server's
   opinion. Tasks and results sync with messages for free.
3. **Quality controls** — recomputable contribution scores per member
   (files contributed, consents given, labels cast), a dispute/flag queue
   (signed flags any member can raise, visible to moderators), and
   `group_dataset_health` that reports pin status, consent coverage, missing
   chunks and delegates into the existing 🩺 `dataset_health` tooling where
   the materialised files match its input shapes.
4. **Frontend + docs in step** — contribute-with-license UI, a dataset panel
   (pin, verify button, health, flags, tallies), FAQ/README/WHATS_MISSING
   updates, and a manual checklist gate for a real two-machine dataset run
   (checklist 39). Consent is append-only in v1 — withdrawal is documented
   as out of scope, not silently ignored.

---

## Wave 4 — compute-sharing ladder (each rung proven before the next)

| Rung | What | Exists today | New work |
|---|---|---|---|
| 1 | **Independent jobs** — experiments, evals, inference, data processing; no gradient sync, stragglers harmless | `group_compute.py` scheduler + 1,000-PC simulation (`group_compute_sim.py`) | Live workers, real job dispatch, payout-of-effort accounting |
| 2 | **WAN training jobs** — internet-scale version of the existing Pipe/DDP exports (2–5 LAN PCs, auto-benchmarked layer slices) | `train_ddp.py`, `train_pipe.py` + socket test harness | Straggler tolerance, checkpoint/resume, **signed checkpoints + spot-check re-evaluation before accepting any worker's update** (anti-poisoning = tamper-proof training) |
| 3 | **Large-group fine-tuning** — LoRA/adapters as signed artifacts gossiped between members, low-frequency sync (the documented answer to the WAN wall) | **built** — `lora_gossip.py` + simulator + ladder; gate 42 open | live small-cohort tests (checklist 42) |
| 4 | **Specialised labs** — the flagship path: group data (Wave 3) → **from-scratch small models first** as end-to-end proof → scale up honestly → **fine-tune a 4B open base model** as the realistic flagship (rocket-science template) | **built** — chain bridge + measurement hook + recipes; gates 43–45 open | the heavy runs themselves (GPU, real machines) |

**Flagship decision (2026-12-08): both paths, sequenced.** Small from-scratch models
prove the pipeline end-to-end; the 4B rocket-science specialist is delivered as a
fine-tune of an open base model; from-scratch scales upward only as fast as the
published capacity math allows. A *from-scratch* 4B on hobby hardware is not
promised — the docs say so plainly.

**Audience mapping:** learners enter at Rungs 1–2 with guided templates;
professionals at Rung 3; labs at Rung 4.

### Wave 4 build order — Rung 1 first (written 2026-12-10)

**All four items built 2026-12-10** (472 backend tests; compute route smoke 12/12;
open manual gate = checklist 40). Rungs 2–4 stay planned until that gate passes.

Original build order (each rung proven before the next starts):
Rung 1 (independent jobs) builds in four items:

1. **Signed job + result records** (`backend/app/group_jobs.py`): a job is a
   signed record — `jobId` = hash of its spec — over a group file (v1 kind =
   byte-range scan: task *i* hashes its slice of the file, so anyone holding the
   file can recompute any output). Results are signed batched claims
   (≤25 tasks per record, each with its SHA-256); a task pays **once** — the
   first claim by feed order wins, later duplicates are recorded but never
   double-counted, and every member recomputes the same tally. Records never
   render as chat.
2. **Live dispatch**: submit a job → `assign_workload` (the existing consent-
   gated scheduler) hands tasks to workers that are online, consented, idle and
   running the worker path; a worker claims tasks, computes the real byte-range
   hashes against its copy of the file, and posts result batches. Requests
   refuse work the worker cannot verify (missing file copy → refuse, not guess).
3. **Effort accounting**: per-worker task counts (unique wins), jobs touched,
   deterministic order, verified `@names` — honest arithmetic in the feed, with
   the docs stating plainly that accounting is not payment.
4. **Frontend + docs in step**: submit-job form and job list with per-task
   status, worker toggle with the consent/idle wording, effort table, FAQ +
   README + WHATS_MISSING + checklist item 40 (real two-machine job run).

### Wave 4 build order — Rung 2 (WAN training jobs) (written 2026-12-10)

**All four items built 2026-12-10** (482 backend tests; open manual gate =
checklist 41; the torch-side measurement hook into `lan_training` is the
documented remaining wiring, policy and records are built and tested).

Built on the existing coordinated-LAN training (`lan_training.py` +
`lan_train_worker.py`, invite/approve, bundle import with metadata/shape
validation). The new work is tamper-proof training: no worker's update is
trusted because of who sent it — only because it survived verification.
Four items, torch-free cores so the suite stays honest without torch:

1. **Signed checkpoint chain** (`backend/app/wan_training.py`): a run is a
   chain of signed `train_checkpoint` records — `checkpointId` =
   hash({runId, round, weightsHash, prevCheckpointId}) — so the accepted
   history is content-addressed and append-only; skipping, reordering or
   rewriting a round breaks the chain by arithmetic. Rounds whose deadline
   passes with no valid submission proceed with who arrived; late arrivals
   are recorded as stale, never applied out of order.
2. **Spot-check re-evaluation before any accept**: an acceptance is (a)
   intact signature + chain, (b) the update's declared metrics re-checked
   against a held-out spot-check by the coordinator (and optionally a
   verifying member) within an honest band — a poisoned or lying update is
   refused with a message naming the check that failed, and the refusal is
   itself a signed record everyone can read.
3. **Checkpoint/resume + straggler tolerance**: run state persists
   (round, accepted chain head, verdicts) so a restart resumes exactly;
   stragglers are skipped by deadline with their names on the record, and
   skipped rounds never corrupt the chain.
4. **Frontend + docs in step**: run panel (round, chain head, spot-check
   verdicts, straggler list), FAQ + README + WHATS_MISSING + checklist
   item 41 (real two-machine run, including one deliberately poisoned
   update that must be refused on both machines).

### Wave 4 build order — Rung 3 (large-group fine-tuning) (written 2026-12-11)

**All four items built 2026-12-11** (489 backend tests; open manual gate
= checklist 42). The documented answer to the WAN wall for large groups:
gossip small signed adapter artifacts, merge low-frequency.

1. **Signed adapter artifacts** (`backend/app/lora_gossip.py`): parent
   hash lineage (all-zero genesis = from base model; anything else must
   EXIST in this group's feed or it is refused by name), rank/alpha/
   steps bounds, weights SHA-256, content-addressed `artifactId`,
   rate-limited posts; never rendered as chat.
2. **Deterministic merge plan + signed merges**: latest un-merged
   artifact per member (global order; superseded artifacts never
   re-enter; banned excluded like labelling tallies), sorted by
   artifactId → byte-identical on every store; a merge pins the sorted
   input ids plus the merged output SHA-256 and refuses empty plans,
   consumed inputs and duplicate rounds by name. The torch-side merge
   that produces the output bytes is the documented hook.
3. **Honest capacity math** (`simulate_adapter_gossip` +
   `scripts/lora_ladder.py` + GROUPS_AT_SCALE §7): 875× less per cycle
   than the full model, the WAN-wall column (~140 TB/member/day at
   constant step sync), and the limits stated in the same breath —
   gossip-ALL is O(n²), so the pattern suits small/medium cohorts until
   selective gossip is designed. Labelled simulation; the real rung is
   checklist 42.
4. **Adapter panel + docs**: post/list/plan/merge UI in the LAN groups
   detail, FAQ, README, WHATS_MISSING #27, checklist 42.

**Rung 3 status — large-group fine-tuning: built.** Manual gate 42
(live 3–5 machine small-cohort run) is open — never claimed early.

### Wave 4 build order — Rung 4 (specialised labs, the flagship) (written 2026-12-11)

**All four items built 2026-12-11** (495 backend tests; open manual
gates = checklists 43–45). The flagship path: from-scratch small models
as end-to-end proof, recipes for scaling, honest 4B fine-tune doc.

1. **Checkpoint bridge** — a finished coordinated-LAN session posts its
   weights hash + held-out accuracy as the next signed checkpoint
   (run created on first use; the group id is bound into the SIGNED
   invite so every joining computer sees the same target). Accept gate,
   refusals and closes apply from then on; any chain refusal is
   recorded on the session, never a silent skip.
2. **Measurement hook** — `measure_weights` / `POST
   /api/lan-training/measure` re-evaluates the saved bundle on its
   held-out split for real and refuses BY NAME when PyTorch, the
   dataset or the file is missing — an unmeasurable checkpoint can only
   become "spot-check incomplete".
3. **Lab recipes + scaling honesty** — `docs/LAB_RECIPES.md`: recipe 1
   from-scratch (runs today), recipe 2 scale-up within the CPU-beta
   limits, recipe 3 the 4B LoRA fine-tune marked MANUAL (no GPU and no
   base-model download in this sandbox — documentation of the intended
   run, never claimed). No report generator — the printable one-page
   report stays cancelled; chain verification lives in `chain_state`.
4. **Panel + docs** — training UI shows the chain binding, posted round
   and named refusals; FAQ + README + WHATS_MISSING #28 + checklist
   43–45.

**Rung 4 status — specialised labs: built.** Manual gates 43–45 are
open — never claimed early.

---

## Wave 5 — product & packaging

- **Packaging:** group creation (username only) → chat → contribute data → share my
  GPU → train with my group, each screen stating honestly what runs locally, what
  leaves the machine, and what it costs in compute.
- **Local-first economics:** the app + optional relay/bootstrap + updates (pricing set later, not in the docs yet).
  Near-zero hosting because members' machines do the work.
- **Stage-3 gates before charging** (from PRODUCT_VISION): installer proven on a
  real Windows PC, code signing, automatic updates with a repair path that never
  touches user projects, licence clarity (MIT repackaging reality — decide
  deliberately, protect the name), feature-gating keys (honest, not a fortress),
  merchant-of-record payments (Paddle/Lemon Squeezy class), live website with a
  download and a buy button.
- **Progression UX:** the same app visibly advances a user from learner →
  professional → lab (templates → real exports → group training runs).
- **No-toolchain release bundle** ✅ *built 2026-12-11*: the prebuilt
  web app (`frontend/dist`) is committed and every release tarball
  (`scripts/make_release.sh`) ships it plus offline pip wheels and a
  `MANIFEST.sha256`, so a fresh machine needs only Python 3.9+ —
  `./install.sh` skips Node entirely, installs from the bundled wheels
  first, and fetches CPU-only PyTorch as its single automatic download.
  Stage-3 gates (Windows installer proof, code signing, merchant of
  record, live website) remain open by design — they need the real
  world, not this sandbox.
- **Offline licence module** ✅ *pulled forward and built 2026-12-08 (12 tests)* —
  `backend/app/licensing.py`: seller-side `keygen/issue/verify/status` CLI, Ed25519
  signatures, machine-bound or portable licences, expiry, feature flags, watermarked
  serials; free mode with no key and no licence. Feature gates get wired to the UI
  when the product picks which features are paid.

---

## Cross-cutting: tamper-proof (the standing requirement)

1. **One language per component** — each part written in the language fastest and
   safest at that part (C++ engine, C++ window, Node server, Python authoring
   tools), so no single script can rewrite what another layer guarantees. See
   [NATIVE_ARCHITECTURE.md](./NATIVE_ARCHITECTURE.md).
1b. **Performance-critical paths go in fast languages (standing rule,
   2026-12-08):** every new component whose hot path is compute- or
   throughput-bound — protocol transport, gossip/anti-entropy, schedulers,
   hashing/signature verification, dataset assembly, training loops — is written
   in **C++** (or **Rust** where a Rust toolchain is available; it is not in the
   current build environment, so C++ is the default). Scripting languages are
   reserved for glue, authoring tools and integration code that must live inside
   an existing runtime (e.g. export generators feeding the Python trainer).
2. **Sign everything that travels:** messages, feeds, data receipts, datasets,
   checkpoints, releases. **Verify before accepting** — locally and in the protocol.
3. **Reproducible builds + signed manifests** — `native/build/MANIFEST.sha256`
   exists; signed tags/releases follow with Wave 5.
4. **Three-way parity as a lie-detector** — the shape simulators (TS/Python/C++)
   must agree case-by-case in CI; the same discipline extends to any protocol code
   shared across components.
5. **Open protocol docs** so a third party can verify our claims without trusting us.
6. **Fail-safe, never fail-silent** — wrong key → refuse, tampered hash → stop,
   unknown state → say so (the repo's honesty rule, promoted to protocol rule).
7. **No hidden telemetry.** Local-first means the default is silence.

---

## Honest walls (do not cross without evidence)

- 10,000 members ≠ 10,000 computers of usable power — offline, heterogeneous,
  slow, and private-by-default members ([GROUPS_AT_SCALE.md](./GROUPS_AT_SCALE.md)).
- Constant-gradient WAN training is impractical on ordinary internet → low-frequency
  sync, adapter gossip, and job-based compute are the designed answers.
- NAT traversal and moderation are the two structural walls of P2P
  ([P2P_GOSSIP_MESSAGES.md](./P2P_GOSSIP_MESSAGES.md) — relay + blocklists are the
  designed answers, not compromises).
- A from-scratch 4B model needs far more than 4K hobby GPUs → fine-tune is the
  flagship; from-scratch scales only with published measurements.
- No claim of beating a named commercial model based on member count — ever.
- Correlation is not causation; confidence is the model's opinion, not accuracy.

---

## Verification gates (what must be proven on real hardware before claims)

1. Real PyTorch runs of everything marked "done in code" — stages 1/2a/2b, Wave-0
   spreadsheet export end-to-end, batch prediction (this sandbox has no torch).
2. Stage 0: build + run the Windows installer on a real PC; report what breaks.
3. Live multi-machine tests: LAN groups on separate real computers; multi-PC
   training exports on a real 2–5 PC LAN; then the Wave-2 ladder.
4. Wave-1 protocol: real-internet hole-punch/relay test between two real networks.
5. Every gate gets its exact steps in [MANUAL_TEST_CHECKLIST.md](./MANUAL_TEST_CHECKLIST.md)
   **before** the feature is called ready.

---

## Decisions log

| Date | Decision |
|---|---|
| 2026-12-02 | Delivery order table agreed (PRODUCT_VISION): 2c next; stage-3 gates before charging |
| 2026-12-08 | Scope: 2c remainder + honesty fixes ("2c_b"); **no printable report**; docs updated as code lands |
| 2026-12-08 | North star restated: P2P groups + compute sharing, local-first, username-only chats, collective data, specialised models (4B rocket-science flagship), learner→lab progression, tamper-proof |
| 2026-12-08 | **Pricing deferred from the docs** (owner: "do not add pricing yet") — no price numbers in the repo until the owner sets them for real |
| 2026-12-10 | Wave 3 consent model | Consent is a signed record from the same key that shared the file, against an allowlisted license set, and is append-only in v1 (withdrawal documented out of scope). The dataset pin is recomputable by every member from feed + local bytes — verification is arithmetic, not the owner's word |
| 2026-12-10 | Wave 2 transport shape | One global fanout tree would require an address per member — private groups deliberately have none. The reference tree becomes bounded-degree (F=8) epidemic forwarding over reachable peers; feed apply is idempotent so loops are impossible; simulation numbers are labelled simulation, and the real rungs (checklist 36–38) are the only things called "at scale" |
| 2026-12-08 | NAT punch claims | `sync_real` reports `path: "direct"` only when the peer's authenticated probe actually arrived, otherwise `"relay"`; the real-internet run is checklist 34 — until it passes on two real networks the docs say "hole-punching, tested on local sockets", never "works across the internet" |
| 2026-12-08 | Wave 1 items 1–2 shipped: `app/identity.py` (Ed25519 identity, signed username claims, first-seen registry with deterministic renames) + claims riding the signed group feed with `messages()` display names; identity key becomes the group account key at store open; 367 backend tests green |
| 2026-12-08 | Wave 1 items 3–4 shipped: `app/moderation.py` + store APIs (signed ban/unban records in the feed, forged bans inert, bans hide messages everywhere and release squatted names) and `app/relay.py` (ciphertext-only store-and-forward, capability mailboxes, HMAC-gated pulls that never register, `python -m app.relay`); 382 backend tests green |
| 2026-12-08 | Licence module pulled forward per owner ("build licenses"): `app/licensing.py` + seller CLI, machine binding, watermark serials, free-mode default, WHATS_MISSING #17 and checklist item 33 updated; 394 backend tests green |
| 2026-12-08 | Wave order: **chats first, then data, then compute** |
| 2026-12-08 | Flagship: **both paths sequenced** — small from-scratch proof first, then 4B fine-tune |
| 2026-12-08 | Wave 0 close-outs kept first; this master plan file added |
| 2026-12-08 | **Fast-language standing rule:** performance-critical components in C++ (Rust where installable); start Wave 0 |
| 2026-12-08 | Wave 0 items 1–2 shipped: spreadsheet code export (`app/export_tables.py` → `table_model.py`), stdlib `.xlsx` reader (`app/xlsx.py`) wired into upload; FAQ/WHATS_MISSING/PRODUCT_VISION/checklist updated; 330 backend tests green |
| 2026-12-08 | Wave 0 items 3–5 shipped: three language bugs fixed (Unicode tokenizer, shared Unicode `slugify`, EN/ES/hi stopword lists — pre-fix record kept in the advisor panel), knowledge-pack AES-GCM encryption at rest with plaintext migration + wrong-key/tamper/missing-key refusal tests, docs updated in step; Wave 0 complete |

---

## Related documents

- [PRODUCT_VISION.md](./PRODUCT_VISION.md) — pricing, gates, stage table (the money detail)
- [ROADMAP_2_AUDIT.md](./ROADMAP_2_AUDIT.md) — CNNbuddy 2.0 wishlist checked against code
- [GROUPS_AT_SCALE.md](./GROUPS_AT_SCALE.md) / [P2P_GOSSIP_MESSAGES.md](./P2P_GOSSIP_MESSAGES.md) / [LAN_GROUP_SECURITY.md](./LAN_GROUP_SECURITY.md) — the group/P2P machinery and its walls
- [NATIVE_ARCHITECTURE.md](./NATIVE_ARCHITECTURE.md) — one-language-per-part tamper layering
- [WHATS_MISSING.md](./WHATS_MISSING.md) — what has never been claimed
- [MANUAL_TEST_CHECKLIST.md](./MANUAL_TEST_CHECKLIST.md) — what a sandbox cannot prove
