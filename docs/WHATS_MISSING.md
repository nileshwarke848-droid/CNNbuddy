# What's missing (the honest list)

No fluff here. If you read one file before believing anything about this app, read this.

## Things people assume exist and don't

1. **No live "friends' computers" network.** There is no service anywhere in this repo that lets strangers or friends pool machines across the internet to train, share models, or chat. What exists: tested *reference algorithms* (`backend/app/group_scale.py`, `backend/app/p2p.py`) and *exports you can run yourself* (`train_ddp.py`, `train_pipe.py`). The wiring to make them a product is unfinished Phase 2.
2. **No training of ChatGPT-size models.** Nothing in your hardware can do that, and no setting will. Small CNNs: yes. A 7B chat model fine-tune: needs one NVIDIA GPU, minimum. Video-generation training from scratch: research-lab territory. The Guide says this too, in plain words.
3. **No offline chat from pure P2P.** A message needs a live peer path (or a friend's always-on PC as a relay). No servers → no guarantee; phone off → no delivery. That's the medium, not a bug.
4. **No "no restrictions".** Your node in any P2P network stores content you never consented to read, and you are legally responsible for what your machine relays. Allowlists, blocklists and reputation exist for a reason.
5. **No billion-user group safety team.** The rate-limit code stops floods; it does not stop scams culturally. Billion-scale safety = organizations, not functions.
6. **No cloud, no accounts, no sync.** By design. Losing your laptop = losing projects (back up `.cnnbuddy.json` files).
7. **Grad-CAM** = where it looked, not why it's right. Treat it as a hint.
8. **The desktop bridge** (Game Lab controlling your real screen) is experimental and unverified on real desktops.
9. **The Windows installer is unsigned** → SmartScreen warnings. Normal for unsigned open-source apps, annoying for users.
10. **Everything new shipped this arc (Phases 1.4–1.8) was verified against synthetic/harness tests**, not on your real 5-PC LAN. First real run may need firewall/port fixes (`--master_port=29500`), and some TODO-level polish.

## What "done and verified" covers vs not

| Area | Verified | Not verified |
|---|---|---|
| UI build (`tsc` + `vite` build) | ✓ on every change | Browser quirks on every machine/browser |
| Backend unit tests (`pytest`, 41 tests) | ✓ | Full server runs on your machine (pytorch wheels wouldn't download in the dev sandbox — your install is the real one) |
| Multi-PC exports | Logic-tested vs socket stub, numerically identical to single-process | Real PyTorch + 2–5 real PCs over a real router |
| Simulator parity (TS↔Python) | ✓ 7 cases in CI | Exotic layer stacks outside the 7 |
| Windows NSIS installer | Builds in CI, unsigned | SmartScreen UX on your machines |

## Realistic roadmap (what to expect from the app, honestly)

- **Phase 2 (weeks)**: LAN-only groups for your own PCs (gossip sync, CRDT membership); RAG knowledge pack for My Agent (answers from your files). This is the sweet spot: useful, private, achievable.
- **Phase 3 (months)**: polish, more layers/templates, tauri packaging, model hub of *your* exports.
- **Not on the roadmap, ever**: "an AI of any size", training video-gen from scratch on CPUs, a billion-user chat network, unmoderated public P2P. Physics and law both vote no.

## If you want to help

Run it on two real PCs and report what breaks (ports, firewalls, torch versions). Real bug reports from real LANs are worth more than any roadmap fantasy. See [CONTRIBUTING.md](../CONTRIBUTING.md).
