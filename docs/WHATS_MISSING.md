# What's missing (the honest list)

No fluff here. If you read one file before believing anything about this app, read this.

## Things people assume exist and don't

1. **No internet-wide friends' network or hosted training service.** CNNbuddy has no hosted services by design. The opt-in **Home computer groups** screen can find nearby installs when asked and sync signed/encrypted messages on a trusted private network. A separate opt-in LAN-training beta coordinates small CPU-only DDP sessions on a private network. Neither works across the public internet; there is no relay or remote account system. Discovery is a local-network request, not an always-on directory. The tested reference algorithms (`backend/app/group_scale.py`, `backend/app/p2p.py`) and `train_ddp.py` / `train_pipe.py` exports are separate workflows, not a deployed service.
2. **No training of ChatGPT-size models.** Nothing in your hardware can do that, and no setting will. Small CNNs: yes. A 7B chat model fine-tune: needs one NVIDIA GPU, minimum. Video-generation training from scratch: research-lab territory. The Guide says this too, in plain words.
3. **No offline chat from pure P2P.** A message needs a live peer path (or a friend's always-on PC as a relay). No servers → no guarantee; phone off → no delivery. That's the medium, not a bug.
4. **No "no restrictions".** Your node in any P2P network stores content you never consented to read, and you are legally responsible for what your machine relays. Allowlists, blocklists and reputation exist for a reason.
5. **No billion-user group safety team.** The rate-limit code stops floods; it does not stop scams culturally. Billion-scale safety = organizations, not functions.
6. **No online accounts or cloud backup.** Instead, the opt-in Local encrypted vault is a local profile protected by a passphrase and stores project snapshots in an AES-GCM-encrypted per-user file on this PC. It is not a separate OS identity; while unlocked, project data exists in the local backend's memory. It cannot sync devices or recover a forgotten passphrase. The encrypted file itself still needs a separate offline copy if you want protection from disk loss. It excludes datasets, model weights, API keys, and browser state.
7. **Grad-CAM** = where it looked, not why it's right. Treat it as a hint.
8. **The desktop bridge** (Game Lab controlling your real screen) is experimental and unverified on real desktops.
9. **The Windows installer is unsigned** → SmartScreen warnings. Normal for unsigned open-source apps, annoying for users.
10. **The new LAN message feature has not been tested on separate real computers yet.** Automated tests exercise both ends through a local network connection; different routers and firewalls may need setup.
11. **LAN group messages are encrypted in transit, not on disk.** AES-GCM encryption hides message contents and detects changes while syncing, but IP addresses and traffic size remain visible. The local JSON file is readable by your computer account. Use trusted computers, keep invite codes private, and do not share the file.
12. **The multi-PC training exports have not been tested on your real 2–5-PC LAN.** Automated harness checks are not the same as your router/firewall setup; first run may need firewall or port fixes.
13. **LAN group keys and message history are saved without encryption in a local JSON file** (`backend/data/lan_groups.json`). They are not uploaded, but anyone who can read that file can access the group's saved key and messages. Protect your computer account and backups.
14. **Group removal is limited, not retroactive.** The creator can remove a known message author or rotate the invite, which changes the shared key and means retained computers must import a fresh code before syncing with the updated group. Until updated, old-key computers may still sync with one another. Only computers whose message has synced to the creator are listed for removal. Messages or secrets already copied cannot be erased, and a removed computer can sync again if someone deliberately gives it the new invite. Older groups created before owner signing keys were added must be recreated. Group keys and the owner signing key are still stored unencrypted at rest.
15. **My Agent's Knowledge Pack is basic, and saved files are not encrypted.** It extracts text from small TXT, Markdown, CSV, JSON, and searchable PDF files, then finds passages by shared words; it is not semantic search, OCR, or document training. The extracted text is stored unencrypted in `backend/data/knowledge_pack.json`. When the opt-in skill is on, matching passages go to the selected AI provider/server with your question. Check citations and do not upload documents you are not comfortable sending to that provider. The downloadable Python agent does not include this pack.

## What "done and verified" covers vs not

| Area | Verified | Not verified |
|---|---|---|
| UI build (`tsc` + `vite` build) | ✓ on every change | Browser quirks on every machine/browser |
| Backend unit tests (`pytest`, 81 tests) | ✓ | Full server runs on your machine; this sandbox does not have the app's PyTorch runtime, so real training/ONNX export is not verified |
| Local encrypted vault | Tests for passphrase setup/unlock, AES-GCM round-trip, tamper/wrong-password rejection, session expiry, attempt throttling, and project save/load/delete | FastAPI end-to-end and Windows/macOS filesystem-permission behavior on real machines |
| LAN group message sync | Unit-tested AES-GCM encryption, signed feeds, invite checks, replay rejection, rate limits, and a local HTTP round trip | Separate real computers, router/firewall differences, encrypted storage on disk |
| Coordinated LAN training | Unit-tested config bounds, signed/expiring invites, peer identity, consent/approval transitions, PyTorch-version checks, bundle metadata and compatibility gates | A real DDP run with PyTorch on separate computers, actual tensor import/save with PyTorch, router/firewall differences, training-port behavior |
| Multi-PC training exports | Logic-tested vs socket stub, numerically identical to single-process | Real PyTorch + 2–5 real PCs over a real router |
| Simulator parity (TS↔Python) | ✓ 7 cases in CI | Exotic layer stacks outside the 7 |
| Windows NSIS installer | Builds in CI, unsigned | SmartScreen UX on your machines |

## Realistic roadmap (what to expect from the app, honestly)

- **Phase 2 (in progress)**: the app has opt-in LAN groups, on-demand discovery, encrypted signed message sync, owner-controlled invite rotation/removal of known message authors, a basic local Knowledge Pack for My Agent, and an opt-in coordinated LAN-training beta. Still planned: encrypted-at-rest LAN group files and real multi-computer training validation before calling the coordinator production-ready.
- **Phase 3 (months)**: polish, more layers/templates, tauri packaging, model hub of *your* exports.
- **Not on the roadmap, ever**: "an AI of any size", training video-gen from scratch on CPUs, a billion-user chat network, unmoderated public P2P. Physics and law both vote no.

## If you want to help

Run it on two real PCs and report what breaks (ports, firewalls, torch versions). Real bug reports from real LANs are worth more than any roadmap fantasy. See [CONTRIBUTING.md](../CONTRIBUTING.md).
