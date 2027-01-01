# Post-quantum channel: status and benchmark plan (PQ-1)

**Author:** Sheghaf (post-quantum channel, INTERFACES §4) · **Reviewers:** Kareem, Nouran · **Status:** plan, 2 Dec
2026, revised 10 Dec with Kareem's review of #61 and 24 Dec with the first E7 runs. It covers the two parts of PQ-1: keep the smoke test passing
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
3,309 B; "PQ SMOKE TEST: PASS"), and on the laptops in H-3 (25 Nov). It also passed on the workstation image
on 24 Dec (login node, liboqs 0.16.0, the same sizes). To repeat after every rebuild of the image:
`FQML_NO_STAGE=1 FQML_REPO=<your clone> fqml python -m fqml.pq.smoke` (`FQML_NO_STAGE=1`: the smoke test reads no data,
so the wrapper need not copy the parquet there).

**The E7 runs below are trial runs made before Gate 1.** They are not part of Phase 1 and are not reported: SCOPE puts
E7 after Gate 1, and the benchmark of section 3 starts only once Gate 1 is signed off.

**Done on 24 Dec (this PR), on synthetic rows, on a cloud VM:**
1. **The channel carries a real federated run** (`experiments/e7_pq_federated.py`): a server process and 10 site
   processes that train and average over `fqml.pq.link`. In float64 the final weights equal the batched loop's within
   2.6e-9 for four models, and the logits they give within 2.7e-9 (tolerance 1e-7). In float32, all 36 runs with
   another setting or link end with exactly the weights of the `none` run.
2. **Cost numbers** for four settings and two variants (`results/e7/E7_tables.md`). These 40 result files name commit
   `5fe8217`, a local commit: this PR was uploaded through the web page, so its commits have other hashes. The code that
   ran is the one uploaded here, except for the wording of the summary and of comments. The four float64 checks were
   re-run on a laptop at `c20dc48`, once the check looked at the logits too.
3. **Attacks on the link** (`experiments/e7_link_attacks.py`, `results/e7/attacks.md`).
4. **The server no longer waits on a silent client** (`Listener.accept_sites`; before, one connection that said nothing
   held up every site behind it for up to 60 s).

**Done on 1 Jan, on CICIoT2023 rows, on Sheghaf's laptop** (internal until the sign-off, `results/e7_ciciot2023/`):
1. **The same 44 runs** (commit `a1c72ea`, clean checkout): protocol A, fold 0, whole-family sites, 50 local steps.
   Bytes per round are those of the synthetic runs plus 20: the run ID in each signed model is one character longer.
   `default` costs 78,070 bytes per round for `vqc` (15.25× the bare weights) and 1.01× for `mlp_large`. The
   channel changes no weight: all 36 runs with another setting end with exactly the weights of the `none` run.
2. **The batched-loop check fails for `mlp_large`** (1.6e-5 against the tolerance 1e-7), and is reported as failed.
   The cause is the batched loop itself, not the processes or the channel (`experiments/e7_loop_drift.py`, commit
   `2c00143`, `loop_drift.md`): its batched and sequential modes differ by 1.1e-14 after 1 round, 3.5e-13 after 5 and
   1.6e-5 after 20, and the process run equals the sequential mode bit for bit. The tolerance of D3 was measured on
   fewer steps. The other three models pass.
3. **The 14 link attacks on the messages of a federated run** (`--keep-messages`, the first three rounds of site-01
   in the `vqc` `default` run): the same outcomes as on synthetic messages (`attacks.md`).

**Still missing, in order of importance:**
1. **The workstation.** Bytes will not change; times will. Until the sign-off nothing here is a reported result, and
   the project still does not say "post-quantum secured federation" (SCOPE).
2. **S6 on `main`.** The runs are done, three on a laptop (Docker) and three on the workstation, with the same byte
   counts on both; the files are on the branch `pq/s6-workstation-results`, in a PR of their own (section 2).
3. **Packet loss.** `wan` and `slow` are emulated by a relay (delay and rate). The 1% loss profile needs `tc netem`,
   which the VM's kernel does not have.
4. **A small device** (Raspberry Pi 5 if funded, else one slow core).
5. **The transport is confirmed at a sync** (D15, question 2). What is built is the proposal of section 3.
6. **No key rotation or revocation:** a compromised site key can only be replaced by hand (`gen --force`, re-pin).

## 2. Before Gate 1 (Phase 1, small)

| What | Command | Output |
|---|---|---|
| Smoke test on the workstation image | `FQML_NO_STAGE=1 FQML_REPO=<your clone> fqml python -m fqml.pq.smoke` | done 24 Dec: PASS |
| S6 on a laptop (Docker) and on the workstation | `python -m spikes.s6_pq_overhead` | done 24 Dec: `results/spikes/S6_pq_overhead_{laptop,workstation}_run{1,2,3}.json`, own PR |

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
  each site its batch indices with the global model; a site draws nothing itself. *As built (24 Dec):* the indices go
  in a sealed message of their own, not inside the model's envelope, and are counted apart: for a 64-parameter model
  they would be larger than the model, and a real deployment does not send them.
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
