# Post-quantum channel: status and benchmark plan (PQ-1)

**Author:** Sheghaf (post-quantum channel, INTERFACES §4) · **Reviewer:** Kareem · **Status:** plan, 2 Dec 2026, for
the sync. It covers the two parts of PQ-1: keep the smoke test passing everywhere, and plan the benchmark that
comes after Gate 1 (E7, D15). Nothing here changes Phase 1.

## 1. Where the channel stands

**Built and tested (Phase 0, D15, PR #12):** `fqml/pq` carries model messages between a server and sites.
- Session keys from a hybrid ML-KEM-768 + X25519 exchange, fresh for every connection; identity keys pinned on
  both sides (no certificate authority); both sides sign the handshake transcript with ML-DSA-65.
- Messages sealed with AES-256-GCM, sequence number in the authenticated data; every model travels as a signed
  envelope (weights, round, purpose, signer).
- Four settings files: `default` (above), `cnsa2` (ML-KEM-1024, ML-DSA-87, SHA-384), and the baselines
  `classical` (X25519, Ed25519) and `none`.
- `tests/test_pq_channel.py`, 42 tests with real liboqs 0.16.0: tampering, replay, reordering, unknown or impostor
  keys, every downgrade pair and a man in the middle editing the handshake are all rejected; keys, ciphertexts
  and signatures interoperate with OpenSSL's FIPS 203/204 implementation; 12 deliberate bugs each turned the suite
  red.

**Smoke test:** `python -m fqml.pq.smoke` runs in CI on every pull request and passed in H-3 on the laptops
(25 Nov). Still to check: on the workstation image (`~/bin/fqml python -m fqml.pq.smoke`), and after every rebuild
of the image.

**Missing, in order of importance:**
1. **The channel has never carried a real federated run.** Every federated experiment runs in one process (the
   batched loop, D3), so no model has crossed a network through `fqml/pq`. Until it does, the project cannot say
   "post-quantum secured federation" (SCOPE).
2. **No committed cost numbers.** Spike S6 measured sizes and times once, on a cloud VM; D15 calls the times
   preliminary, and `results/spikes/S6_pq_overhead.json` was never committed.
3. **The transport for E7 is an open question** (D15): an adapter under Flower, or a small server and sites of our
   own over `fqml.pq.link`.
4. **No measurement under realistic links** (delay, loss, low bandwidth) or on small devices, where the larger
   post-quantum keys and signatures matter most.
5. **No key rotation or revocation:** a compromised site key can only be replaced by hand (`gen --force`, re-pin).

## 2. Before Gate 1 (Phase 1, small)

| What | Command | Output |
|---|---|---|
| Smoke test on the workstation image | `~/bin/fqml python -m fqml.pq.smoke` | pass/fail noted in CONTEXT §3 |
| S6 on a laptop (Docker) and on the workstation | `python -m spikes.s6_pq_overhead` | `results/spikes/S6_pq_overhead.json` committed, with the machine in the file |

## 3. The benchmark (E7, after Gate 1)

**Questions.**
1. What does each setting cost per federated round: on the wire, in time, in CPU and memory, on the server and on
   a site?
2. How does that cost change on slow or lossy links, and on a small device?
3. Does every attack on the link fail on a real network, as it does in the unit tests?

**Design.**
- **Transport (decision to take at a sync; proposal):** our own small federated run over `fqml.pq.link`. A server
  process and K site processes; each round the server sends the signed global model, each site trains with the
  existing local step and sends back its signed update, and the server averages. Reason: under Flower, the
  channel's cost would be mixed with gRPC's own framing and TLS. The check that it is correct: with the same seeds,
  the final weights must equal the batched loop's (the same kind of check as Phase 0 amendment 8). A Flower adapter
  can still come later, for a demo.
- **Settings:** `none`, `classical`, `default`, `cnsa2`.
- **Model sizes:** `vqc` (64 parameters), `mlp_p64` (59), `mlp_p3000` (3,000), `mlp_large` (2 × 256 hidden units: 70,152 parameters on the top 8 features, 77,064 on all 35), and a
  1,000,000-parameter array as an upper reference.
- **Federation:** K = 3 and 10 sites, 20 rounds, the sites split, seed 0. Accuracy is not the point here; the
  messages are.
- **Links** (Linux `tc netem` on the lab network): LAN; WAN with 50 ms round trip; constrained link with 200 ms
  round trip, 1% loss and 1 Mbit/s.
- **Devices:** a laptop or workstation node as server; sites on the same machine type, and on a Raspberry Pi 5 if
  the funding request is granted (otherwise a container limited to one slow core as a stand-in, labelled so).
- **Measured per run:** handshake time and bytes; bytes per model message, beyond the bare weights; seal, open,
  sign and verify time; round time; CPU time and peak memory per process; and whether the final weights match
  the `none` run.
- **Sanity check on sizes** (FIPS 203/204, must be reproduced exactly): ML-KEM-768 encapsulation key 1,184 bytes
  and ciphertext 1,088; ML-DSA-65 signature 3,309; ML-KEM-1024 key and ciphertext 1,568 each; ML-DSA-87 signature
  4,627; Ed25519 signature 64.
- **Attacks on the live link** (an attacker container in the lab): a relay that edits handshake fields, replay of
  an old round's model, a downgrade attempt, an impostor site key and an impostor server key. Each must be
  rejected with the named `SecurityError`; the result table lists every attempt and the reason given.
- **Output:** one JSON file per run in `results/e7/`, in the run-ID format (`E7-...`), and a table and chart made
  by script like EVAL-4.

**What it allows us to claim, if the numbers hold:** the federated messages were carried over a hybrid
post-quantum channel at a measured cost per round and per link type, and the listed attacks on the link failed.
It does not cover poisoned updates from a real site with a valid key (robust aggregation, Kareem's chapter) or
message sizes and timing, which stay visible.

**Later, if time allows:** key rotation and revocation of a site key, with the time to re-key measured.

## 4. Proposed order (to agree when Phase 2 is planned)

1. S6 committed; smoke test on the workstation (before Gate 1).
2. Transport decided at a sync; the server and site processes, with the weights check against the batched loop.
3. The cost grid on a LAN; then the netem link profiles.
4. The live attacks in the lab.
5. The small-device runs (Raspberry Pi, if funded).
6. Results, table and chart; the thesis section (see `docs/thesis/OUTLINE_crypto_infrastructure.md`).
