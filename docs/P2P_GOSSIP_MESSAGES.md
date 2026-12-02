# "Every computer around you, connected — and messages load when you come online"

**Status: reference core plus a small LAN-only app feature.** `backend/app/p2p.py` remains a tested in-memory reference core. CNNbuddy also has opt-in Home computer groups (`backend/app/lan_groups.py`) with on-demand local UDP discovery and manual syncing of signed, AES-GCM-encrypted messages over HTTP between private IP addresses. Groups now support bounded content-addressed file attachments (`backend/app/lan_files.py`): the signed feed carries a SHA-256 receipt and peers transfer independently encrypted chunks directly. This is not an always-on directory or full P2P messenger. There is no built-in relay. Group state is encrypted at rest with a Windows DPAPI-protected key or (on other platforms) an owner-only key file; attachment chunks are separately encrypted on disk. Use only with trusted computers and protect OS accounts/backups.

## 1. What you described, in architecture terms

What you asked for is: peers discover stable neighbors → they hold each other's content → when you connect, your device catches up → no central server, no restrictions, no load.

That is exactly **gossip + anti-entropy over signed append-only feeds** (Secure Scuttlebutt's design), with **Kademlia-style peer discovery** for "stable computers around you". Both are in `backend/app/p2p.py`:

- `RoutingTable` — XOR-distance peer selection plus a stability gate (`record_probe` → `stability` score from probe success rate × RTT). "Every computer around you with a stable connection" is literally `stable_peers()`.
- `FeedEntry` / `FeedStore` — per-author signed chains (Ed25519). Each message links `prev_hash` → tamper-evident order per author. **This is the "sort of blockchain" that is right for messaging** — see §3.
- `sync_two_stores()` — the anti-entropy exchange: peers swap `digest()` (who holds what up to which seq), ship only missing tails, verify every entry (signature + chain linkage + seq order), first-seen wins on forks. This is the "messages load as you come online" moment.
- Fork handling: never overwrite first-seen; gaps are refused until earlier entries arrive. No silent history rewriting.

## 2. The two walls (read these before anything else)

**Wall 1 — NAT and "no servers".** Most home routers cannot receive inbound connections. Two random PCs cannot open a socket to each other directly; every real P2P system uses NAT traversal (ICE/STUN/TURN — the same machinery as video calls), and nearly all of them fall back to **relay nodes** for the ~20–30% of pairs that still fail. Briar runs Tor circuits (works persistently), but Briar still isn't "no infrastructure", it's "community infrastructure you can run yourself". A friend's always-on PC with a public port can be that relay for a group — honest, and free.

**Wall 2 — "No restrictions" doesn't exist.** In pure P2P, your device **stores content you didn't ask for**. Spam, scams, CSAM — these transit strangers' machines including yours. The moment a network has no gatekeeper, abuse moves to the edges, and *you* are the edge. Real systems answer with: topic allowlists, reputation jails, blockists, and simply *not enabling public gossip*. The honest version of "no restrictions" is "you choose what your node relays, and your node is your legal responsibility".

## 3. Why not an actual blockchain for chat

- A public ledger makes every "message" a permanent, public, replicated artifact — that's surveillance, not privacy.
- Throughput: ~10–30 tx/s (PoW chains) or one shared consensus bottleneck — group chat is thousands of times denser.
- Cost: per-message fees, forever.
- What you actually get from a blockchain — unforgeable order, tamper evidence — you get cheaper from a **per-author hash-linked signed feed** (exactly what's in `p2p.py`). Consensus is unnecessary for chat because each author orders only their own messages. That's the whole reason SSB exists.

## 4. What "offline messaging" really implies

In pure P2P, a message moves only when sender and receiver (or a common peer) are online. WhatsApp's second grey/blue tick requires a store-and-forward server owned by someone. Offline delivery without any servers is impossible; the practical compromises:

- **Always-on friend shard**: one friend's PC with port-forwarding stores everyone's missing tails — store-and-forward without a company.
- **CNNbuddy's current LAN groups**: computers sync only when CNNbuddy is running and the user presses Sync; file receipts sync with messages, and file bytes require a separate **Sync shared files** action. You can ask CNNbuddy to find devices on the local network, or enter a private IP address. Attachments are limited to 128 MiB per file and are transferred in verified 1 MiB chunks. This is useful for a small trusted home network but is not offline delivery while a computer is off.
- **Delay-tolerant mesh**: Bluetooth/WiFi-direct (Briar model) for emergencies — high latency, not internet scale.

## 5. Capacity & behaviour (honest numbers)

- Gossip amplification is the cost of serverlessness: N nodes, each message replicates O(log N)–O(peers) times. Bandwidth per node grows with network size; there is no free lunch, only a cheaper one than a global server fleet.
- 1e6-node public gossip has never worked as chat (cf. Ethereum gossipsub — used for tiny validator messages, not conversations). Practical ceiling for friendly gossip: hundreds–thousands of nodes, or LAN scale.
- Signature verification is cheap (Ed25519 ~70k ops/s/core) — not the bottleneck. Storage is: unbounded feed growth needs pruning/TTL, implemented per deployment policy.

## 6. Roadmap honesty

| State | Meaning |
|---|---|
| **Now (v1.8.1)** | Tested P2P reference core plus opt-in LAN group create/join, on-demand local UDP discovery, signed messages encrypted during private-IP HTTP sync, request limits, and a small UI. Still needs a real multi-computer test. |
| **Next** | Test HTTPS Internet sync and resumable file transfer across real PCs; add a carefully operated relay only if deployment/hosting is authorized. Message state encryption and local 24-hour redaction are implemented but still need real Windows DPAPI testing. The small LAN groups feature supports creator-controlled invite rotation and removal of known message authors, with limitations documented in the Guide. |
| **Phase 3 (possible)** | Internet pilot for a friend circle with explicit topic allowlist + reputation, one always-on relay; ~one person's months |
| **Never, honestly** | "No restrictions, no servers, no moderation, billions of users" — the three walls above don't care how the UI looks |

## 7. Prior art you should actually read

Secure Scuttlebutt (and "Patchwork"/"Manyverse"), Briar, Status, IPFS/libp2p (gossipsub), Matrix federation (the "almost this, but federated servers" answer), Kademlia (Maymounkov & Mazières, 2002), CRDT OR-Set (Shapiro et al., 2011).
