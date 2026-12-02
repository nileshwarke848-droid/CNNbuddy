# What's missing (the honest list)

No fluff here. If you read one file before believing anything about this app, read this.

## Things people assume exist and don't

1. **No hosted internet-wide friends' network or training service.** The opt-in **Home computer groups** screen can manually sync or automatically sync with a saved list of up to 10 explicitly entered direct peers every 1 minute to 24 hours, while this computer's backend is running, and reports each address's last success or problem separately. The desktop shell can keep the backend in the tray until the user chooses Quit. It does not provide a relay, offline delivery, public peer directory, or service that accepts uninvited members. Public Internet connections require HTTPS and may still fail behind routers/firewalls. LAN-training remains a separate opt-in beta. Reference algorithms (`backend/app/group_scale.py`, `backend/app/p2p.py`) and `train_ddp.py` / `train_pipe.py` exports are not a deployed service.
2. **No general LLM training workflow.** My Agent can connect to an existing provider/model; that is not training ChatGPT or building an LLM from scratch. Running local models depends on RAM/VRAM, model format/size, and speed tradeoffs; a large commercial-scale model is beyond ordinary desktop hardware. CNNbuddy's current training workflows are for bounded small image models, not general table/text/audio models, fine-tuning LLMs, or frontier-model training.
3. **No offline chat from pure P2P.** A message needs a live peer path (or a friend's always-on PC as a relay). No servers → no guarantee; phone off → no delivery. That's the medium, not a bug.
4. **No "no restrictions".** Your node in any P2P network stores content you never consented to read, and you are legally responsible for what your machine relays. Allowlists, blocklists and reputation exist for a reason.
5. **No billion-user group safety team.** The rate-limit code stops floods; it does not stop scams culturally. Billion-scale safety = organizations, not functions.
6. **No online accounts or cloud backup.** Instead, the opt-in Local encrypted vault is a local profile protected by a passphrase and stores project snapshots in an AES-GCM-encrypted per-user file on this PC. It is not a separate OS identity; while unlocked, project data exists in the local backend's memory. It cannot sync devices or recover a forgotten passphrase. The encrypted file itself still needs a separate offline copy if you want protection from disk loss. It excludes datasets, model weights, API keys, and browser state.
7. **Grad-CAM** = where it looked, not why it's right. Treat it as a hint.
8. **The desktop bridge** (Game Lab controlling your real screen) is experimental and unverified on real desktops.
9. **The Windows installer is unsigned** → SmartScreen warnings. Normal for unsigned open-source apps, annoying for users.
10. **LAN groups and automatic sync have not been tested on separate real computers yet.** Automated tests exercise both ends locally; different routers, firewalls, Windows tray behavior and real TLS setup still need validation.
10b. **Unread counts, desktop alerts, and message search are conveniences, not guarantees.** Counts and the alert switch live in one browser profile on one computer, so another browser or profile starts fresh and shows no history of what you read. Alerts need the browser/OS notification permission, only fire while CNNbuddy is in the background, and silently do nothing if blocked. None of these are delivery receipts — nothing is sent to prove a message arrived or was read. Search only covers message text still stored on this computer, so 24-hour mode removes text from future searches.
10c. **Risky-file labels are filename hints, not antivirus.** The warning is based only on a file's ending (`.exe`, `.zip`, and similar). CNNbuddy does not scan file contents, cannot detect malware, and does not stop anyone from renaming a dangerous file to look harmless.
11. **LAN group metadata remains visible to the network.** Messages/files are encrypted in transit and group state is authenticated-encrypted at rest, but IP addresses and approximate traffic size remain visible. Local encryption does not protect against malware or someone already using your OS account. Use trusted computers, keep invite codes private, and protect backups.
12. **The multi-PC training exports have not been tested on your real 2–5-PC LAN.** Automated harness checks are not the same as your router/firewall setup; first run may need firewall or port fixes.
13. **LAN group history is now authenticated-encrypted in local app storage**, and legacy plaintext group files are upgraded in place. Windows protects the storage key with the current user's DPAPI; other operating systems use an owner-only key file. Backups, OS-account compromise, and recovered old filesystem blocks remain outside this protection. Keep both the encrypted state and key protected; a missing/mismatched key makes the app fail safely rather than overwrite chats. Protect your computer account and backups.
14. **Group removal is limited, not retroactive.** The creator can remove a known message author or rotate the invite, which changes the shared key and means retained computers must import a fresh code before syncing with the updated group. Until updated, old-key computers may still sync with one another. Only computers whose message has synced to the creator are listed for removal. Messages or secrets already copied cannot be erased, and a removed computer can sync again if someone deliberately gives it the new invite. Older groups created before owner signing keys were added must be recreated.
15. **My Agent's Knowledge Pack is basic, and saved files are not encrypted.** It extracts text from small TXT, Markdown, CSV, JSON, and searchable PDF files, then finds passages by shared words; it is not semantic search, OCR, or document training. The extracted text is stored unencrypted in `backend/data/knowledge_pack.json`. When the opt-in skill is on, matching passages go to the selected AI provider/server with your question. Check citations and do not upload documents you are not comfortable sending to that provider. The downloadable Python agent does not include this pack.

## What "done and verified" covers vs not

| Area | Verified | Not verified |
|---|---|---|
| UI build (`tsc` + `vite` build) | ✓ on every change | Browser quirks on every machine/browser |
| Backend unit tests (`pytest`, 105 tests) | ✓ | Full server runs on your machine; this sandbox does not have the app's PyTorch runtime, so real training/ONNX export is not verified |
| Local encrypted vault | Tests for passphrase setup/unlock, AES-GCM round-trip, tamper/wrong-password rejection, session expiry, attempt throttling, and project save/load/delete | FastAPI end-to-end and Windows/macOS filesystem-permission behavior on real machines |
| LAN group message sync | Unit-tested AES-GCM encryption, signed feeds, invite checks, replay rejection, rate limits, and a local HTTP round trip | Separate real computers, router/firewall differences, encrypted storage on disk |
| Coordinated LAN training | Unit-tested config bounds, signed/expiring invites, peer identity, consent/approval transitions, PyTorch-version checks, bundle metadata and compatibility gates | A real DDP run with PyTorch on separate computers, actual tensor import/save with PyTorch, router/firewall differences, training-port behavior |
| Multi-PC training exports | Logic-tested vs socket stub, numerically identical to single-process | Real PyTorch + 2–5 real PCs over a real router |
| Simulator parity (TS↔Python) | ✓ 7 cases in CI | Exotic layer stacks outside the 7 |
| Windows NSIS installer | Builds in CI, unsigned | SmartScreen UX on your machines |

## Realistic roadmap (what to expect from the app, honestly)

- **Phase 2 (in progress)**: the app has opt-in LAN groups, on-demand discovery, encrypted signed message and file sync, owner-controlled invite rotation/removal of known message authors, opt-in automatic sync for explicitly configured peers while the backend runs, a basic local Knowledge Pack for My Agent, and an opt-in coordinated LAN-training beta. Still needed: separate-computer/Windows background-worker validation and real multi-computer training validation before calling the coordinator production-ready. Millions-member communities are only a hosted sharded-broadcast design, not an existing feature.
- **Phase 3 (months)**: polish, more layers/templates, tauri packaging, model hub of *your* exports.
- **Not on the roadmap, ever**: "an AI of any size", training video-gen from scratch on CPUs, a billion-user chat network, unmoderated public P2P. Physics and law both vote no.

## If you want to help

Run it on two real PCs and report what breaks (ports, firewalls, torch versions). Real bug reports from real LANs are worth more than any roadmap fantasy. See [CONTRIBUTING.md](../CONTRIBUTING.md).
