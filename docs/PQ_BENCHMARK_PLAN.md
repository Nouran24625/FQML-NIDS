# Post-quantum channel: status and benchmark plan (PQ-1)

**Author:** Sheghaf (post-quantum channel, INTERFACES §4) · **Reviewers:** Kareem, Nouran · **Status:** plan, 2 Dec
2026, revised 10 Dec with Kareem's review of #61. It covers the two parts of PQ-1: keep the smoke test passing
everywhere, and plan the benchmark that comes after Gate 1 (E7, D15). Nothing here changes Phase 1.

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

**Smoke test:** `python -m fqml.pq.smoke` runs in the team image in CI on every pull request and on every merge to
`main`; it passed on `main` at 72dab3b (10 Dec: ML-KEM-768 key 1,184 B, ciphertext 1,088 B; ML-DSA-65 signature
3,309 B; "PQ SMOKE TEST: PASS"), and on the laptops in H-3 (25 Nov). Still to check: on the workstation image,
on the login node, `FQML_NO_STAGE=1 FQML_REPO=$HOME/FQML-NIDS fqml python -m fqml.pq.smoke` (`FQML_NO_STAGE=1`: the
smoke test reads no data, so the wrapper need not copy the parquet there), and again after every rebuild of the
image.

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
| Smoke test on the workstation image | `FQML_NO_STAGE=1 FQML_REPO=$HOME/FQML-NIDS fqml python -m fqml.pq.smoke` | pass/fail noted in CONTEXT §3 |
| S6 on a laptop (Docker) and on the workstation | `python -m spikes.s6_pq_overhead` | `results/spikes/S6_pq_overhead.json` committed, with the machine in the file |

## 3. The benchmark (E7, after Gate 1)

**Questions.**
1. What does each setting cost per federated round: on the wire, in time, in CPU and memory, on the server and on
   a site?
2. How does that cost change on slow or lossy links, and on a small device?
3. Does every attack on the link fail on a real network, as it does in the unit tests?

**Design.**
- **Transport (proposal; Kareem agrees in his review of #61, to confirm at a sync):** our own small federated run
  over `fqml.pq.link`. A server process and K site processes; each round the server sends the signed global model,
  each site trains with the existing local step and sends back its signed update, and the server averages. Reason:
  under Flower, the channel's cost would be mixed with gRPC's own framing and TLS. A Flower adapter can still come
  later, for a demo.
- **The same random draws as the batched loop.** `run_fedavg` (`fqml/fl/batched.py`) takes every random choice of a
  round (which sites train, which rows go in each local batch) from one generator. Separate processes would each
  draw their own and train on different batches. So the server draws them, as the batched loop does, and sends
  each site its batch indices with the global model (inside the signed envelope); a site draws nothing itself.
  (The other way, each site replaying the server's generator up to its own turn, is easier to get wrong.)
- **Two checks that it is correct, kept apart:**
  1. *Processes against the batched loop:* same seeds, same data; the final weights must agree **within the
     tolerance of `fqml.fl.equivalence.compare_modes`** (1e-7, float64; its largest difference on real data was
     1.1e-10, D3), not bit for bit: the batched loop trains all sampled sites in one batched tensor operation, so
     its sums run in a different order from one site per process, and floating-point results depend on the order.
     Run once per model size, as in Phase 0 amendment 8.
  2. *Channel against no channel:* the same process run with `default`, `cnsa2` and `classical` must end with
     weights **exactly equal** to the `none` run, since the channel only carries bytes and every value is sent
     exactly. Any difference means a bug in the channel or the serialiser.
- **Settings:** `none`, `classical`, `default`, `cnsa2`.
- **Model sizes:** `vqc` (64 parameters), `mlp_p64` (59), `mlp_p3000` (3,000), `mlp_large` (2 × 256 hidden units: 70,152 parameters on the top 8 features, 77,064 on all 35), and a
  1,000,000-parameter array as an upper reference.
- **Federation:** 20 rounds, seed 0. K = 10 on the sites split as in the federated finals (8 attack types per
  site). K = 3 on the IID split: the sites split needs every one of the 33 attack types held by some site, so
  K = 3 would need at least 11 types per site, a different split from any reported run. Accuracy is not the point
  here; the messages are, and a message's size does not depend on the split.
- **Links** (Linux `tc netem` on the lab network): LAN; WAN with 50 ms round trip; constrained link with 200 ms
  round trip, 1% loss and 1 Mbit/s.
- **Devices:** a laptop or workstation node as server; sites on the same machine type, and on a Raspberry Pi 5 if
  the funding request is granted (otherwise a container limited to one slow core as a stand-in, labelled so).
- **Measured per run:** handshake time and bytes; bytes per model message, beyond the bare weights; seal, open,
  sign and verify time; round time; CPU time and peak memory per process; and the two weight checks above.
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
2. Transport confirmed at a sync; the server and site processes, with the server drawing the batches, and both
   weight checks (within tolerance against the batched loop; exactly equal against `none`).
3. The cost grid on a LAN; then the netem link profiles.
4. The live attacks in the lab.
5. The small-device runs (Raspberry Pi, if funded).
6. Results, table and chart; the thesis section (see `docs/thesis/OUTLINE_crypto_infrastructure.md`).
