# CNNbuddy documentation index

**New here? Read in this order:**

1. **[START_HERE.md](./START_HERE.md)** — zero-to-trained-your-first-CNN in ~20 minutes, no coding words required. (This is the one for you if you're a "vibecoder".)
2. **[WHAT_IT_CAN_DO.md](./WHAT_IT_CAN_DO.md)** — the full feature list, explained in plain words with examples.
3. **[WHATS_MISSING.md](./WHATS_MISSING.md)** — the honest list of what this app does **not** do, what would be needed, and what's planned. Read this so nobody sells you dreams.
4. **[PRODUCT_VISION.md](./PRODUCT_VISION.md)** — the proposed next direction: two modes, more data types, a polished Windows app, realistic steps toward LLMs and shared computing, and **why someone would pay** (what is sellable, what must be true first, and the agreed delivery order).

**How it works underneath:**

4. **[ARCHITECTURE.md](./ARCHITECTURE.md)** — the map: what the frontend (the page), backend (the kitchen), and the files on disk do.
5. **[GROUPS_AT_SCALE.md](./GROUPS_AT_SCALE.md)** — the honest math and machinery for groups as large as a billion (spoiler: possible only as broadcast-style groups; here's the proof and the design).
6. **[P2P_GOSSIP_MESSAGES.md](./P2P_GOSSIP_MESSAGES.md)** — the "every stable computer around you, messages load when you come online" design — Secure Scuttlebutt-class architecture, with the two walls (NAT, moderation) stated plainly.
7. **[LAN_GROUP_SECURITY.md](./LAN_GROUP_SECURITY.md)** — local message encryption, temporary retention, resumable files, and the requirements/limits for direct HTTPS peer sync.

**Inside the code:**

8. **[../backend/README.md](../backend/README.md)** — the Python side vs. what lives where, file by file.
9. **[../frontend/README.md](../frontend/README.md)** — the React side file by file.
10. **[../desktop/README.md](../desktop/README.md)** — the standalone Windows installer build and the older developer launcher.
11. **[../website/README.md](../website/README.md)** — deploy the public site on Vercel and submit it for Google indexing.
12. **[../CONTRIBUTING.md](../CONTRIBUTING.md)** — how to work on this repo (tests, checks, branches, honesty rule).

Everything in this repo is free (MIT license) and runs offline on your machine.
