# CNNbuddy 2.0 roadmap — the honest audit

**Audited on 2026-12-02 against commit `7fcd45c` (version 1.9.0).**
The "CNNbuddy 2.0 Development Roadmap" lists six deliverables (A–F) plus a table of
candidate blocks. This document walks every one of them and says, with the file that
proves it: **already built**, **not built yet but worth building**, or **don't build
this** (impossible today, or it would make the app worse). Nothing here changes the
goals — the older plans in `PRODUCT_VISION.md`, `WHATS_MISSING.md` and
`MANUAL_TEST_CHECKLIST.md` all still stand. This is the map of what is left.

Marks used:

| Mark | Meaning |
|---|---|
| ✅ | Built, wired end to end, and covered by the test suite |
| 🟡 | Not built yet — worth building, no rewrite needed |
| 🔴 | Don't build as described: blocked behind the graph engine, or it would make the app worse |

---

## 0. The one fact that decides half of this roadmap

**The canvas is a chain, not a graph.** Blocks live in an ordered list
(`layers` in `frontend/src/App.tsx`). Node positions are computed from the list
index — `x: 60, y: i * 118` — and the connection lines are derived from
"the block above feeds the block below". The two dots on each block
(`frontend/src/components/CNNNode.tsx`, one `Handle` top, one bottom) are
decorative.

There is a real consequence worth stating plainly: **dragging a line between two
blocks does nothing.** `onConnect` writes to an `rfEdges` state that no other part
of the app reads. Training, both code exporters, the shape simulators and
`/api/check-model` all follow the list order, not the drawn lines. That is an
honesty bug independent of every roadmap item below, and it should be fixed either
way — see §B.

Everything in the roadmap that says *multiple connections*, *branching*, *merging*,
*Add / Concatenate / Split / Merge as graph operations*, *Inception*, *U-Net* or
*multi-head attention* sits behind one decision: keep the chain, or build a graph
engine.

What the graph engine actually costs (this is the estimate the roadmap is missing):

- a new data model — each block stores `inputs: [ids]` instead of relying on array order;
- topological ordering plus cycle detection, and a migration for projects already
  saved in `localStorage`;
- shape propagation **per edge** instead of per position;
- both simulators rewritten and kept identical — `backend/app/shapes.py` and
  `frontend/src/lib/simulate.ts`, which CI compares case by case via
  `scripts/check_simulators.py`;
- `build_model` rewritten from `nn.Sequential` to an explicit `forward` with named
  branches, and `estimate_model_parameters` (`backend/app/model_limits.py`) with it;
- both code exporters (`backend/app/export.py`) plus the offline
  `frontend/scripts/quick-export-check.ts`;
- the shared-training bounds in `backend/app/lan_training.py`, which silently refuse
  any type they don't know;
- Grad-CAM layer discovery (`backend/app/gradcam.py`, `frontend/src/components/GradCamPanel.tsx`);
- roughly 25 other files that switch on layer type.

Realistically that is weeks of focused work, and it has to land as one piece: a
half-graph app — where some lines are real and some are decorative — is strictly
worse than today's honest chain. **Recommendation: treat it as its own branch and
its own release, not as a canvas tweak.**

One encouraging note: the graph *operations* already work inside blocks. ResBlock
adds its skip connection, Bottleneck adds a 1×1 skip when shapes differ, Inverted
Residual adds when shapes match, and SE Block multiplies by learned channel weights.
The maths is proven in this codebase. What is missing is exposing a join to the user.

---

## A. Smart Block Library

| # | Goal | Status | Where it stands |
|---|---|---|---|
| A1 | Search blocks by name or keyword | ✅ | `frontend/src/components/ToolPalette.tsx` filters all 139 tools by label, description and category |
| A2 | Beginner / Advanced filter | 🟡 | Not built. No level tag exists on any tool. Cheap and high value — see below |
| A3 | Explain terms in plain English | ✅ mostly | Guide has 21 layer cards (`icon, name, family, plain, tip`) mirrored in `backend/app/content.py` and `frontend/src/lib/content.ts`; `frontend/src/components/PropertiesPanel.tsx` adds per-setting hints like "groups = filters → depthwise, the MobileNet trick" |
| A4 | Show compatible input and output shapes | ✅ | Both simulators, per-node shape chips, per-edge shape labels, and `POST /api/check-model` |
| A5 | Show whether a block works with images or spreadsheets | 🟡 | The rule exists in code but the UI never shows it |
| A6 | Show export compatibility before exporting | 🟡 | Same: the app only speaks at export time |

**A2 — beginner/advanced filter (build it).** Needs a `level` tag on each tool in
`frontend/src/lib/tools.ts`, a persisted toggle next to the search box, and honest
counts wherever the docs quote them. Decide the default deliberately: the app's
promise is beginners first, so the default should be *Beginner*, with the full
library one click away. Do not make "Advanced" mean "unvalidated" — every block in
either mode must still run end to end.

**A5 — image vs spreadsheet badges (build it, cheap).** The knowledge is already
computed: `PICTURE_ONLY_LAYERS` (16 block types) and `TABLE_FRIENDLY_LAYERS`
(`groupnorm`, `alphadropout`, `gaussnoise`) in `backend/app/model_limits.py`,
applied by `plan_table_model` with a plain-English reason per skipped block, and
turned into real spreadsheet layers by `table_model_from_plan` in
`backend/app/model.py` (`groupnorm` → LayerNorm, `gaussnoise` → training-only
noise). What is missing is showing it *before* the user builds the model:
mirror those two sets in TypeScript, badge the toolbox drawer, and dim picture-only
blocks when a spreadsheet dataset is selected. Reuse the planner's existing
sentences verbatim so the app never explains the same thing two different ways.

**A6 — export compatibility up front (build it, cheap).** `backend/app/export.py`
already refuses by name with a full sentence (`_NEEDS_A_CLASS` holds the display
name and the plain reason; `_UNSUPPORTED` and `_UNSUPPORTED_KERAS` are separate
because PyTorch can express `adaptivepool` and `pixelshuffle` while Keras cannot).
Surface exactly those strings as a small badge on the block and in the Export
dialog, so a beginner sees "Keras can't do this one — use PyTorch, or remove it"
while building instead of after 20 minutes of training.

---

## B. Better Canvas Support

| # | Goal | Status | Notes |
|---|---|---|---|
| B1 | Support multiple connections per block | 🔴 | Blocked on the graph engine (§0) |
| B2 | Visible branching and merging | 🔴 | Blocked on the graph engine |
| B3 | Auto-alignment of blocks | ✅ | The stack is rigid by construction — always tidy |
| B4 | Undo / redo | ✅ | `frontend/src/App.tsx`: Ctrl/Cmd+Z, Ctrl+Shift+Z, Ctrl+Y, plus toolbar buttons |
| B5 | Multi-selection | 🟡 | Not built; not blocked, but ReactFlow selection plumbing is fiddly — medium effort |
| B6 | Copy / paste / duplicate groups | 🟡 partly | Duplicating one block exists (`frontend/src/components/LayersEditor.tsx`, the ⧉ button); copy/paste of a selection does not |
| B7 | Zoom and pan | ✅ | ReactFlow `Controls`, `fitView`, `minZoom={0.4}` |
| B8 | Minimap | 🟡 low | One `<MiniMap/>` line — but on a strictly vertical chain it is clutter, not navigation |

**B3 and B8 — don't chase these.** Because positions come from the list index, the
canvas is always aligned and always fits the screen; a minimap and a "tidy up"
button solve problems this layout does not have. Worse, adding free dragging *now*
would let a user arrange blocks into a picture that contradicts the model the app
actually trains. Free placement only becomes honest after the graph engine lands.

**B6 — copy/paste is cheap without a graph.** With a chain, the clipboard is just an
array of block specs, and the app already has `appendSpecs` for inserting arrays
(every preset and composite tool uses it). Ctrl+C / Ctrl+V / Ctrl+D on the selected
block, plus "duplicate this and the next N", is a contained change.

**The fix that matters most in this section:** make the connection dots honest.
Two acceptable options, in order of preference:

1. **Make `onConnect` mean something real in a chain** — dragging from block A onto
   block C moves A to sit after C (or inserts a copy there). That is a genuine
   editing improvement, needs no graph engine, and stops the app ignoring an
   action the user took.
2. If that is not built, remove the visual affordance: keep the lines, drop the
   interactive handles and the connect cursor.

Either way, silently discarding a user's drag is the one behaviour in this list I
would call a defect rather than a missing feature.

---

## C. Advanced Inspector

| # | Goal | Status | Notes |
|---|---|---|---|
| C1 | Input and output dimensions | ✅ | Node chips, edge labels, PropertiesPanel, `/api/check-model` |
| C2 | Model settings | ✅ | `frontend/src/components/PropertiesPanel.tsx`, with limits matching the backend |
| C3 | Explain the maths in simple language | ✅ partly | Plain hints exist; there is no per-block "why this shape" arithmetic line |
| C4 | Trainable parameters per block | 🟡 | The total is computed; the per-block split is not returned or shown |
| C5 | Estimate compute cost | 🟡 | Nothing exists — no FLOPs or MACs anywhere in the repo |

**C4 — build it, it's a small refactor.** `estimate_model_parameters` in
`backend/app/model_limits.py` already walks every block, tracks channels/spatial/flat
and accumulates a total. Returning a per-block list alongside the total (and
mirroring it in TypeScript) lets the Inspector say the single most useful sentence
in the whole app: *"this one block is 82% of your model's parameters."* It also makes
the size limit explainable instead of mysterious (the ceiling changed on
2026-12-04 — see E4 below).

**C3 — build the "why this shape" line.** The arithmetic already exists in both
simulators; showing it ("34 × 34 because padding 1 adds 2, then stride 2 halves it")
turns the Inspector from a readout into a teacher. This is exactly the "simple
language" goal, and it costs no new maths.

**C5 — buildable, but label it honestly.** Convolution cost is analytic and needs no
PyTorch: roughly `kernel² × in × out × H × W ÷ groups` multiply-adds, plus
`in × out` for dense layers. Worth having for comparisons of the kind the docs
already make ("Global Average Pooling uses more than 5× fewer parameters than
Flatten on 64×64 photos"). Two rules if it ships: call it *"roughly how much maths"*,
never convert it into a promised training time — CPU wall-clock depends on thread
count, memory, thermals and whatever else is open — and keep it out of any refusal
logic, since an estimate must never be the reason the app blocks a user.

---

## D. Intelligent Architecture Assistant

**Status: 🔴 as described / 🟡 if re-ordered. This is the largest gap between the
roadmap and the app.**

What exists today: `frontend/src/components/AgentStudio.tsx` defines an assistant
called Sage with one optional tool, `train_cnn`, which is advertised only when the
user enables local training and the backend is online; every run still requires a
separate approval. `backend/main.py` exposes `POST /api/agent/chat`; it forwards
`model`, `messages`, `temperature` and optional tools only to OpenAI over HTTPS or
to a loopback Ollama server. It refuses arbitrary provider URLs, limits CORS to
known local UI origins, and does not store chat requests. The Knowledge Pack is
local and keyword-based, with matching excerpts forwarded only after the user
opts in. So: no goal-to-architecture proposal, no block placement, or explanation
generation. A cloud key is needed for OpenAI, but local Ollama chat needs no key.

Why the literal version is the wrong first step: the mechanism is easy (one more
tool plus `appendSpecs`), but an assistant that proposes shapes our own simulators
then refuse makes the app feel broken, and a beginner cannot tell a confident
sentence from a correct one.

**Build the offline proposer first — it keeps the goal and drops the risk.** Every
part is already here: 18 presets verified end to end on MNIST and CIFAR-10
(20,042–2,360,138 parameters, all under the cap), both shape simulators,
`modelVerdict`, the size limits, and `plan_table_model` for spreadsheets. A
rule-based proposer takes "I want to sort 64×64 photos of leaves into 4 kinds" and
returns two or three candidate architectures built from those presets, each one
validated through the *same* simulator the canvas uses, each with a plain-English
reason and a parameter count. Deterministic, free, works with no key, no network,
and cannot hallucinate a shape.

Then layer the LLM on top for narration and refinement — and keep the roadmap's own
rule: **the user approves before anything is placed or trained.** No assistant,
rule-based or otherwise, should ever modify the canvas silently.

---

## E. Architecture Validation

| # | Goal | Status | Notes |
|---|---|---|---|
| E1 | Detect incompatible connections | ✅ | Both simulators refuse with a reason; `/api/check-model` answers before training |
| E2 | Explain dimension mismatches | ✅ | e.g. "Grouped/depthwise conv needs input channels (16) divisible by groups (32). Add a Pointwise (1x1) conv first…" |
| E3 | Identify unused blocks | 🔴 | Meaningless in a chain — see below |
| E4 | Warn about excessive parameters | ✅ built 2026-12-04 | The fixed cap became a 10-billion ceiling plus a memory rule that warns and refuses in plain English |
| E5 | Detect unsupported export targets early | 🟡 | Known at export time only (§A6) |
| E6 | Suggest corrections without changing the model | ✅ | Refusals suggest fixes and never mutate the user's layers |

**E3 — don't build this now.** In a chain every block is on the path by construction,
so an "unused blocks" check can only ever return *"nothing unused"*. Shipping a
validator that always says "all good" trains users to ignore validators. It becomes
a real, valuable check the day the graph engine lands — put it on that branch's list.

**E4 — built on 2026-12-04, in a different shape than this page first proposed.**
The owner replaced the fixed 5,000,000-parameter cap with a **10-billion ceiling**
(`CNNBUDDY_MAX_PARAMETERS` can lower it, never raise it) plus a memory rule in
`backend/app/model_limits.py`: every parameter is four bytes and training with Adam
needs four copies, so each million parameters costs about 15 MB while training. The
app now prices a model before building it, warns when training would need more than
half the machine's memory, and refuses only when it cannot fit at all — with the
numbers in the sentence. `/api/check-model` returns the same figures and the canvas
shows them. A fixed number was the wrong instrument: it blocked a 5-million model on
a workstation and would have allowed a 4-billion model on a laptop. Two honest gaps
remain, recorded in `WHATS_MISSING.md`: the Windows memory reader has not been run
on real Windows, and the estimate covers weights, gradients and momentum but not the
pictures themselves. Per-block counts from C4 are still worth having — they make the
warning specific ("this one block is 82% of it").

---

## F. Model Comparison

**Status: 🟡 not built — and the blocker is storage, not maths.**

Nothing persists a run. `history` in `frontend/src/App.tsx` is React state: the accuracy/loss
curves and logs disappear on reload. Trained weights are written per project
(`data/…/model.pt` for images, `data/tables/<name>.pt` for spreadsheets) and the
next run overwrites them. So there is no "model A" and "model B" to compare — the
comparison feature has to be preceded by a run history.

Buildable order, cheapest first:

1. **Parameter count** — already computed; store it with the run.
2. **Model size** — the weights file size in bytes; already on disk.
3. **Training duration** — already streamed in the training logs; timestamp the run.
4. **Accuracy and loss curves** — already streamed; store the points.
5. **Saved runs list** — a new JSON store. This inherits the project's existing
   honesty obligations: say where it lives, keep it local, and give it the same
   retention clarity the group-file cleanup already documents.
6. **Side-by-side view** — a table plus overlaid curves, reusing `frontend/src/components/ResultsChart.tsx`.

**🔴 Don't publish inference speed as a comparison number.** On a CPU laptop,
per-image timing varies with thread count, thermals, cache state and background
apps; two runs of the same model can differ by more than the difference between
two models. A "2.3× faster" badge built on that is a false claim with the app's
name on it. If timing is wanted at all, show it as *"rough timing on this PC"*
measured over a decent batch, never as a ratio between models, and never as a
promise about the user's machine.

---

## Candidate blocks

| Block in the roadmap | Status | Verdict and reason |
|---|---|---|
| Dilated Convolution | 🟡 | **Build it.** The only genuinely new capability in this table: a wider view without losing resolution. Needs a `dilation` parameter in `conv2d`, the shape maths in both simulators (`+ 2 × padding − dilation × (kernel − 1)`), `dilation_rate` in the Keras export, LAN bounds, and the settings panel. It also retires a stale claim — the docs once advertised dilated convolutions that did not exist |
| Separable Convolution | ✅ | **Already possible; don't add a block type.** The *Depthwise Conv* tool and the *MobileNet Depthwise Block* preset are pointwise → depthwise → pointwise, which is exactly separable convolution. A new type would be a third name for one recipe, and each new type touches ~25 files. Add a Guide card and, if wanted, one preset |
| Transposed Convolution | ✅ | Built — `convtranspose` (filters ≤ 512, kernel ≤ 11, stride ≤ 8, padding ≤ 10), exported to PyTorch and to Keras when `padding == 0` or `kernel − 2×padding == stride` |
| Batch Normalization | ✅ | Built — `batchnorm`, family *Keep it steady* |
| Instance Normalization | 🔴 | **Skip.** It is GroupNorm with `groups = channels`, which the settings panel already allows. A separate type is a 25-file change for zero new capability. Add a hint or a preset instead |
| RMS Normalization | 🔴 | **Skip.** Exotic for 2-D beginner image models, and `nn.RMSNorm` only exists in recent PyTorch — it would put the bundled offline CPU build at risk for no beginner benefit |
| GELU | ✅ | Built — activation kind `gelu`, with its own toolbox entry |
| Mish | ✅ | Built — activation kind `mish` |
| Hard-Swish | 🔴 | **Skip.** SiLU/Swish is already there; Hard-Swish is a mobile-hardware approximation of it with no teaching value here. If ever wanted it is one entry in the activation table, not a new block |
| Adaptive Average / Max Pooling | ✅ | Built — `adaptivepool` (`avg` or `max`, output 1–256), plus `gap` and `globalmaxpool` |
| Add, Concatenate, Split, Merge | 🔴 | **Blocked on the graph engine** — these *are* graph operations, and a chain cannot express them. Worth noting the maths is already proven inside blocks: ResBlock and Bottleneck add their skip connections, Inverted Residual adds when shapes match, SE Block multiplies by learned weights. What is missing is a user-visible join |
| Depthwise Convolution | ✅ | Built — `conv2d` exposes a `groups` setting (groups = filters → depthwise), with the *Depthwise Conv* tool and the *MobileNet Mini* and *MobileNet Depthwise Block* presets |
| Multi-Head Attention | 🔴 | **Blocked twice:** it needs a graph (it joins a sequence to itself) and it needs sequence/token concepts this app does not have — it works on one photo at a time, not on token lists. Its image-shaped cousin, **Spatial Attention**, is built. Do not promise transformers; `WHAT_IT_CAN_DO.md` already lists them as needing a graph |

**Net result for the block table:** 7 of the 13 rows are already built, 1 (Dilated
Conv) is worth building, and 5 should be skipped or deferred — three because they
duplicate something the app can already do, two because they need the graph engine.
That is the pattern across the whole roadmap: the block library is close to done,
and the remaining ambition is concentrated in one architectural decision.

---

## Suggested order of work

Keeps every existing goal, including stage 2c from `PRODUCT_VISION.md`, and puts
the honesty fix first:

1. **Make the connection dots honest** (§B) — small, and it removes a place where
   the app ignores something the user did.
2. **Badges in the toolbox and on blocks:** image-vs-spreadsheet, export
   compatibility, validation warnings (A5, A6, E4, E5) — reuse the backend's exact
   sentences.
3. **Per-block parameter counts + the "why this shape" line** (C4, C3) — one
   refactor, and it powers the excessive-parameter warning too.
4. **Beginner / Advanced filter** (A2), defaulting to Beginner.
5. **Copy / paste / duplicate group** (B6); multi-selection (B5) if time allows.
6. **Offline rule-based architecture proposer** (D) — the biggest visible "2.0"
   win available without the graph engine, and it needs no API key.
7. **Saved runs + side-by-side comparison** (F), minus inference speed.
8. **Compute-cost estimate** (C5), labelled "roughly how much maths".
9. **Dilated Convolution** — the one new block worth its cost.
10. **The graph engine** (§0) — its own branch and release, with the chain kept
    working until parity, CI and the manual checklist all pass on the new model.
    B1, B2, E3, Add/Concatenate/Split/Merge, Inception, U-Net and multi-head
    attention all wait here.

Still ahead of all of it, from the existing plan: **stage 2c** — the printable
one-page report and code export for spreadsheet models — and the stage 3 gates
(a real Windows install, code signing, auto-update, licensing and payments).

---

*Related: `WHATS_MISSING.md` (what the app has never claimed), `WHAT_IT_CAN_DO.md`*
*(what is real today), `MANUAL_TEST_CHECKLIST.md` (what a human must verify on real*
*hardware), `PRODUCT_VISION.md` (the paid path and the gates before it).*
