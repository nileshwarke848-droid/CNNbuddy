# CNNbuddy documentation index

**New here? Read in this order:**

1. **[START_HERE.md](./START_HERE.md)** — zero-to-trained-your-first-CNN in ~20 minutes, no coding words required. (This is the one for you if you're a "vibecoder".)
2. **[WHAT_IT_CAN_DO.md](./WHAT_IT_CAN_DO.md)** — the full feature list, explained in plain words with examples.
3. **[WHATS_MISSING.md](./WHATS_MISSING.md)** — the honest list of what this app does **not** do, what would be needed, and what's planned. Read this so nobody sells you dreams.
4. **[PRODUCT_VISION.md](./PRODUCT_VISION.md)** — the proposed next direction: two modes, more data types, a polished Windows app, realistic steps toward LLMs and shared computing, and **why someone would pay** (what is sellable, what must be true first, and the agreed delivery order).

**Before you trust it:**

5. **[MANUAL_TEST_CHECKLIST.md](./MANUAL_TEST_CHECKLIST.md)** — the one list of things automation cannot prove (real PyTorch, interactive desktop/browser behavior, live Ollama/GGUF compatibility, Windows packaging, and separate computers), in the order that finds problems fastest. Nothing is asked mid-build; this is the whole ask at the end.

**What is left to build:**

0. **[MASTER_PLAN.md](./MASTER_PLAN.md)** — the wave map and product development vision: north star (P2P groups, username-only chats, collective data, shared compute, specialised models), Waves 0–5 in build order, the tamper-proof rules, honest walls, and the decisions log. Read this first if you want the whole picture.

6. **[ROADMAP_2_AUDIT.md](./ROADMAP_2_AUDIT.md)** — the CNNbuddy 2.0 roadmap checked item by item against the code: what is already built, what simply has not been written yet, and what should **not** be built (with the reason and the file that proves it). Read this before planning any new feature.
7. **[ADVISORY_TEXT_AND_LEXICONS.md](./ADVISORY_TEXT_AND_LEXICONS.md)** — “should CNNbuddy learn language?” asked of a scripted panel of six advisors: LLM-style layers and bundled lexicons are **not** approved, a character-level “sort my text” model is, and three real language bugs (Devanagari tokenising, ASCII-only names, English-only stopwords) — all three fixed on 2026-12-08.
8. **[AGENT_WORKSPACE_SPEC.md](./AGENT_WORKSPACE_SPEC.md)** — the current local-first agent scope: GGUF-to-Ollama import, CNN tools, desktop file/command tools, sandbox-browser boundaries, verification gaps, and the rule that shared group compute is not volunteer inference/training.

**How it works underneath:**

8. **[ARCHITECTURE.md](./ARCHITECTURE.md)** — the map: what the frontend (the page), backend (the kitchen), and the files on disk do.
9. **[GROUPS_AT_SCALE.md](./GROUPS_AT_SCALE.md)** — the honest math and machinery for groups as large as a billion (spoiler: possible only as broadcast-style groups; here's the proof and the design).
10. **[P2P_GOSSIP_MESSAGES.md](./P2P_GOSSIP_MESSAGES.md)** — the "every stable computer around you, messages load when you come online" design — Secure Scuttlebutt-class architecture, with the two walls (NAT, moderation) stated plainly.
11. **[LAN_GROUP_SECURITY.md](./LAN_GROUP_SECURITY.md)** — local message encryption, temporary retention, resumable files, and the requirements/limits for direct HTTPS peer sync.

**Inside the code:**

12. **[../backend/README.md](../backend/README.md)** — the Python side vs. what lives where, file by file.
13. **[../frontend/README.md](../frontend/README.md)** — the React side file by file.
14. **[../desktop/README.md](../desktop/README.md)** — the standalone Windows installer build and the older developer launcher.
15. **[../website/README.md](../website/README.md)** — deploy the public site on Vercel and submit it for Google indexing.
16. **[../CONTRIBUTING.md](../CONTRIBUTING.md)** — how to work on this repo (tests, checks, branches, honesty rule).

Everything in this repo is free (MIT license) and runs offline on your machine.
