# FQML-NIDS — Decision Log

One entry per decision that changes how the project is built or run.
Format: what was decided, why (with the measurement), who decided, and what would make us revisit it.

Numbering: D1–D7 are Phase 0. D8–D14 are reserved for the Phase 1 decisions listed under "Pending
decisions". D15 is the post-quantum channel (5 Nov). D16 and D17 are Phase 1 decisions added on 16 Nov.
A number is never reused.

---

## D1 — Quantum simulator for training: our PyTorch state-vector simulator

**Date:** 17 Oct 2026 · **Owner:** Sheghaf (quantum) · **Status:** accepted — matched to `fqml/models/vqc.py`, tests pass in CI (run #4)

**Decision.** Train the VQC with our own PyTorch simulator (`fqml/quantum/torch_sim.py`).
PennyLane stays as the reference implementation (a unit test checks both give the same outputs and
gradients) and for the shots / noisy / IBM-hardware paths.

**Evidence (Spike S1 + Kaggle tests, batch = training samples per step, 8 qubits, L = 3, 8 classes):**

| Backend | Machine | samples/s |
|---|---|---|
| PennyLane default.qubit + backprop, 8 threads | Nouran's Mac | 870 |
| PennyLane lightning.qubit + adjoint | Nouran's Mac | 118 |
| PennyLane default.qubit, 1 thread | Kaggle CPU | 760–1,150 |
| Our PyTorch simulator, 1 thread | Kaggle CPU | 2,150–2,580 |
| Our PyTorch simulator, batch 1,280 | Kaggle T4 GPU | 48,755 |
| Our PyTorch simulator, batch 4,096 | Kaggle T4 GPU | 71,646 |

Correctness check vs PennyLane: max output difference 4.0e-16, max gradient difference 1.1e-15.

**Revisit if:** the circuit changes in a way the simulator does not support (then add it, with a test).

---

## D2 — CPU runs: 1 thread per run, several runs in parallel

**Date:** 17 Oct 2026 · **Owner:** all · **Status:** accepted

**Decision.** On CPU machines, each run uses 1 thread (`OMP_NUM_THREADS=1`), and several runs share
the machine: **6 on the Mac, 8 on the Windows laptop, 4 on a Kaggle CPU session** (measured 17 Oct).

**Evidence (S1, PennyLane default.qubit):**
- Mac, 1 run × 8 threads: 870 samples/s total.
- Mac, 8 runs × 1 thread: 1,400–1,790 samples/s each; 6 finished, 2 ran out of Docker memory.
  Total ≈ 10,000 samples/s (≈ 11× more work).
- Kaggle CPU, 1 run × 2 threads: 547 samples/s. 4 runs × 1 thread: ~400 each, total ≈ 1,600 (≈ 3×).
- Mac with Docker memory raised to 8 GB: 8 copies all finish, but the total stays ~9,570–9,900 samples/s,
  the same as 6 copies, so the Mac is CPU-bound and 6 is enough.
- Windows laptop: 1 run 991 samples/s; 6 copies ~3,010 total; 8 copies ~3,640 total, so 8 is best.
  The Mac does about 2.7x the laptop's work.

**Why:** the 8-qubit circuit is too small to split across threads; threads spend more time coordinating
than computing.

**Revisit if:** a long (overnight) run shows the laptop slowing down from heat.

---

## D3 — Federated simulation for experiment sweeps: batched FedAvg loop (ACCEPTED)

**Date:** 17 Oct 2026 · **Owner:** Kareem (federation) · **Status:** accepted 2 Nov 2026 (all four members). Flower stays for E7 and the demo.

**Proposal.** For E1–E5 and E8, simulate federated rounds with our own loop that trains all sampled
clients of a round together in one GPU batch (each client keeps its own weights). Keep Flower for
E7 (post-quantum channel, real messages) and the defense demo.

**Why:** the GPU speed in D1 only appears when many samples run together (batch ≥ 1,280 =
20 clients × 64). Flower trains clients one by one, which would lose most of that gain.

**Effect on compute (plan version B: full rounds and clients, E5 shots only at evaluation):**
~950 h (Mac, old way) → ~87 h (Mac, D2) → ~12–17 h (one Kaggle T4 with D1 + D3).
*Note, 16 Nov 2026:* these hours were computed for the old run matrix (`results/run_matrix.csv`, never
committed), which is replaced by the E0 version 2 matrix (Phase 0 amendments, item 2). The speed
measurements below stand; the totals are to be recomputed for the new matrix.

**Evidence (Spike S2, 20 clients x 50 steps x batch 64 per round):** equivalence test batched =
sequential passes (6 of 6, PR #1). Laptop CPU, 1 thread: VQC 16.9 s per round batched vs 25.4 s
sequential; MLP 0.06 s. Kaggle T4 GPU: VQC 1.8 s per round.

**Open questions:** how Byzantine attacks, robust aggregators and DP-SGD plug into the batched loop;
check results match a Flower run on a small case.

*Amendment, 16 Nov 2026 (item 8):* the equivalence test used random numbers only. It now also runs on
traffic-like data in CI and on real CICIoT2023 rows wherever the cleaned file exists
(`fqml/fl/equivalence.py`, `tests/test_fedavg_real_data.py`); the federated trial run (FED-4) calls
`compare_modes` on its own data before round 1.

*Checked on real data, 18 Nov 2026:* `python -m fqml.fl.equivalence` on 20,007 rows of the cleaned
CICIoT2023 (top-8 features, IAT excluded; 3,293 exact duplicate rows in the sample; smallest client 10 rows
under Dirichlet 0.1): **8 of 8 cases pass** (VQC 8-class and binary, entanglement-free VQC, MLP; IID and
Dirichlet 0.1). Largest difference between batched and one-client-at-a-time training 1.1e-10 in the weights,
4.6e-11 in the logits (tolerance 1e-7). Record: `results/checks/fedavg_equivalence.json`. Phase 0
amendment 8 is closed.

---

## D4 — DP-SGD per-sample gradients: expanded weights on the PyTorch simulator

**Date:** 17 Oct 2026 · **Owner:** Nouran (privacy) · **Status:** accepted

**Decision.** For record-level DP-SGD on the VQC, compute per-sample gradients with method D:
every sample in the batch gets its own copy of the weights, and one backward pass returns all
per-sample gradients. Implemented in `TorchVQC.logits(x, theta, scale, bias)`; tested in
`tests/test_torch_sim.py::test_per_sample_gradients_in_one_pass`.

**Evidence (Spike S3, Nouran's Mac, 1 thread, batch 64, 8 classes; all methods match reference A):**

| Model | Method | s per batch | s per DP client round (50 steps) |
|---|---|---|---|
| PennyLane VQC | A micro-batches of 1 | 0.681 | 34.0 |
| PennyLane VQC | B retain-graph | 0.672 | 33.6 |
| PennyLane VQC | C vmap | 2.122 | 106.1 |
| PyTorch simulator | A micro-batches of 1 | 0.200 | 10.0 |
| PyTorch simulator | C vmap | 0.023 | 1.1 |
| **PyTorch simulator** | **D expanded weights** | **0.010** | **0.5** |
| MLP-matched | B retain-graph | 0.003 | 0.2 |

**Effect:** DP-SGD costs about the same as normal training (the earlier ×3 planning assumption is
dropped). Closes the Plan §14 risk "per-sample gradients for quantum models" (Medium / High).
Fallback if ever needed: method C (vmap), also correct.

---

## D5 — Library versions are frozen in a lock file

**Date:** 17 Oct 2026 · **Owner:** Nouran · **Status:** accepted

**Decision.** Every machine installs exact versions: `requirements/lock.txt` (139 libraries, from
`pip freeze` of the working image) plus `requirements/torch-version.txt` (torch 2.14.1). The Dockerfile
installs only from these and ends with `pip check`. `requirements.txt` stays as the short human list.
On Kaggle: `pip install -c requirements/lock.txt <packages>` keeps Kaggle's GPU torch and pins the rest.

**Why:** a fresh install picks the newest versions of the day; Kaggle already had torch 2.11 while
Docker had 2.14. Identical versions are a Gate 0 requirement.

**Evidence:** rebuilt image: 14 tests pass, 1 skipped; PQ smoke test pass; CI green (run #6); same image
builds on the Mac and the Windows laptop.

**How to change a version or add a library (always in a pull request):**
1. Add it to `requirements.txt`.
2. `docker compose -f docker/compose.yml exec dev pip install <library>`
3. Re-freeze: `pip freeze --exclude-editable | grep -viE '^(torch|liboqs-python|nvidia-|triton)' | sort`
   inside the container, written to `requirements/lock.txt`.
4. Rebuild the image, run `pytest`, open the pull request; CI must be green.

---

## D6 — VQC circuit version 2: no dead parameters

**Date:** 20 Oct 2026 · **Owners:** Sheghaf (quantum) + Kareem · **Status:** accepted 2 Nov 2026 (Sheghaf approved the PR)

**Problem.** In the original circuit (version 1: RY(x), RY(θ0), RZ(θ1), then CNOTs) the last layer's RZ
angles are followed only by CNOTs and the Z readout, so they can never change the output. Measured
(gradient = 0 for all inputs): 8 of 48 angles dead for 8 classes; 9 for binary (also the last RY on the
readout qubit). So the "parameter-matched" MLP was matched against parameters that never train.

**Decision.** Circuit version 2: per layer RY(x), **RZ(θ1), RY(θ0)** (RZ between the two RYs), then
CNOTs; the readout uses the **last** n_out qubits (binary: qubit 7). Same parameter count (50 binary,
64 for 8 classes), so the matched MLP and every interface stay the same. Implemented in `vqc.py`,
`torch_sim.py`, `qiskit_circuit.py` (shared layout in `fqml/quantum/layout.py`); version 1 kept only to
reproduce old runs.

**Evidence.** `tests/test_torch_sim.py::test_dead_parameters`: version 1 = 8 (8-class) / 9 (binary)
dead angles; version 2 = **0** for ring and chain. PennyLane = PyTorch simulator = Qiskit for every
variant (tests). Accuracy: see D7 (version 2 is equal or better). Speed: ~2,730 vs ~2,310 samples/s
on 1 CPU thread (Spike S5).

---

## D7 — Entangler: CNOT chain instead of ring; transpile at optimization level 3

**Date:** 20 Oct 2026 · **Owners:** Sheghaf + Kareem · **Status:** accepted 2 Nov 2026 (Sheghaf approved the PR)

**Decision.** Use a CNOT **chain** (q → q+1, no 7 → 0 link) instead of the ring. For hardware (E6),
transpile with Qiskit **optimization level 3** and prefer IBM Heron backends (Marrakesh, Kingston, Fez).

**Evidence (Spike S4, IBM fake backends, 3 layers, best of 3 transpiler seeds):**

| | Ring | Chain |
|---|---|---|
| 2-qubit gates on chip (opt 1–3) | 60 (24 + 36 added for routing) | **21 (0 added)** |
| Depth (opt 2–3) | ~151 | **~43** |
| Est. success, Heron (Fez / Marrakesh / Kingston), opt 3 | 0.77 / 0.82 / 0.82 | **0.89 / 0.92 / 0.88** |
| Est. success, Eagle (Brisbane / Sherbrooke), opt 3 | 0.55 / 0.57 | **0.78 / 0.79** |

IBM heavy-hex chips have no 8-qubit loop, so the ring's closing CNOT needs SWAPs; the chain maps
directly.

**Tuna-17 (Quantum Inspire, QuTech; wiring read from the SDK on 20 Oct 2026: 17 qubits, 24 couplers,
native CZ + RX/RY/RZ; saved in `results/spikes/tuna17_target.json`):** both layouts fit with **0 extra
2-qubit gates** at optimization level 1-3 (Tuna-17's wiring contains 8-qubit loops, unlike IBM's).
Chain: 21 CZ, depth 30-35. Ring: 24 CZ, depth 56-62. No calibration data is published, so no success
estimate. The chain is therefore the better choice on both providers. Optimization levels 0–1 are worse (Sherbrooke levels 0–1 picked a qubit marked broken in the
calibration: est. success 0.000), levels 2 and 3 give the same result.

**Evidence (Spike S5, accuracy, centralised CICIoT2023, 100k train / 20k test, 8 MI-selected features,
1,000 steps × 64, 3 seeds, macro-F1):**

| Task | Ring v1 (old) | Ring v2 | **Chain v2 (new)** |
|---|---|---|---|
| 8-class | 0.429 ± 0.005 | 0.443 ± 0.010 | **0.465 ± 0.013** |
| Binary | 0.758 ± 0.012 | 0.759 ± 0.006 | **0.762 ± 0.018** |

The new circuit is not worse on either task (8-class: +3.6 points). The chain must read the last qubit:
with qubit 0 as readout, 37 of 48 angles would be dead (qubit 0 is only ever a CNOT control).

> **S5 scores are NOT VALID as model performance (16 Nov 2026, Phase 0 amendments, item 2).** They may not
> be quoted in the thesis, the paper or any comparison. What S5 still supports is only the *relative*
> statement above (same data and split for all three circuits), and Phase 1 re-measures it under
> protocol A. Reasons, all visible in this repository: (1) train and test were a random row sample of
> one file (`spikes/s5_circuit_variants.py`, `df.sample`), so neighbouring packet windows of the same
> attack run sit on both sides; (2) that file (cleaned v0) was capped to 1,000,000 rows and de-duplicated
> **before** the split, so the class mix is not the real one; (3) the 8-class runs used `IAT` as one of
> the 8 features (`results/spikes/S5_circuit_variants.json`), a column a public audit ties to the capture
> setup rather than the traffic; (4) 3 seeds on one split measure training noise, not data noise.
> D6 (dead parameters) and the S4 hardware evidence do not depend on S5 and stand.

**Accounts (Gate 0):** IBM Open plan active with backends ibm_fez, ibm_kingston, ibm_marrakesh (all
Heron); Quantum Inspire account active with Tuna-17. Details in `docs/ACCOUNTS.md`.

**Revisit if:** Phase 1 tuning shows a clear accuracy gap at full scale, or IBM's available backends change.

---

## D15 — Post-quantum channel for E7: hybrid ML-KEM-768 + X25519, ML-DSA-65 signatures, pinned keys

**Date:** 5 Nov 2026 · **Owner:** Sheghaf (post-quantum channel) · **Status:** accepted 5 Nov 2026 (Nouran,
owner of INTERFACES section 4, merged PR #12; Sheghaf approved it in PR #12). Interface change: INTERFACES 1.1.0

**Proposal.** `fqml/pq` carries the federated messages of E7 (server ↔ sites) over a channel built from the
NIST post-quantum standards, with the classical and no-protection baselines chosen by one settings file
(`configs/pq/*.yaml`, read by `fqml/pq/config.py`):

| Settings | Session keys | Signatures | Hash |
|---|---|---|---|
| `default` | ML-KEM-768 + X25519 (hybrid) | ML-DSA-65 | SHA-256 |
| `cnsa2` | ML-KEM-1024 | ML-DSA-87 | SHA-384 |
| `classical` (E7 baseline) | X25519 | Ed25519 | SHA-256 |
| `none` (E7 baseline) | — | — | — |

- **Handshake** (`channel.py`): 3 messages; server and site each sign the transcript with a pinned identity
  key (`keys.py`, like SSH known_hosts, no certificate authority); fresh ML-KEM and X25519 keys for every
  connection (forward secrecy); session keys = HKDF(ML-KEM secret ‖ X25519 secret, salt = transcript hash);
  key confirmation both ways. Both sides compare a fingerprint of the settings, so nobody can talk a site
  down to a weaker mode.
- **Messages:** AES-256-GCM with one key per direction and the sequence number inside the authenticated
  data: tampered, replayed, reordered or dropped messages are rejected.
- **Models:** each model travels as a signed envelope (weights + round + purpose + signer + meta such as
  `n_rows`), so an old round's model cannot be replayed and a stored model can be checked later.
- **Transport:** `link.py` (TCP, clear refusal reasons on both sides, byte and time counters for E7).
  Received bytes are never unpickled (`serialize.py`).

**Why hybrid by default:** ML-KEM is young; if a flaw is ever found, X25519 still protects the session
keys, and a recorded session ("harvest now, decrypt later") stays safe unless ML-KEM is broken too. It costs
94 bytes and under 0.5 ms per handshake (S6). `cnsa2` is the all-post-quantum, higher-security option.

**Evidence.**
- `tests/test_pq_channel.py` (42 tests, real liboqs 0.16.0): every mode end to end, in memory and over TCP.
  Rejected: tampered, replayed, reordered or relabelled messages; unknown sites; impostor server and site
  keys; every downgrade pair; a man in the middle editing any handshake field; stale or re-signed models;
  malformed input. liboqs keys, ciphertexts and signatures interoperate with OpenSSL's independent FIPS
  203/204 implementation in both directions. Mutation check: 12 deliberate bugs (e.g. skipping a signature
  check, leaving the sequence number out of the authenticated data) each turned the suite red.
- Spike S6, **preliminary**: cloud Linux VM, 1 thread, Python 3.13. Byte counts are exact on every machine;
  the times must be re-run on the Mac in Docker (`results/spikes/S6_pq_overhead.json`).

| Settings | Handshake CPU (both sides) | Handshake bytes | VQC model message on the wire | 1M-parameter model, send / receive |
|---|---|---|---|---|
| none | 0.05 ms | 308 | 407 B | 4.4 / 1.1 ms |
| classical | 0.7 ms | 638 | 524 B | 15.9 / 9.4 ms |
| pq-768, no hybrid | 0.5 ms | 9,330 | 3,771 B | 11.0 / 10.4 ms |
| **default** | **0.8 ms** | **9,424** | **3,771 B** | **10.9 / 10.9 ms** |
| cnsa2 | 0.7 ms | 12,862 | 5,089 B | 11.0 / 10.7 ms |

**Effect.** Time is not the cost: post-quantum handshakes and model messages take under a millisecond, like
the classical ones. **Bytes are:** +8.8 KB per connection, and every signed model carries the 3,309-byte
ML-DSA-65 signature. For the 64-parameter VQC (256 B of weights) a model message grows from 524 B
(classical) to 3,771 B; for a 1M-parameter model the overhead is under 0.1%. E7 should report bytes per
round, not only time.

**First E7 runs (24 Dec, synthetic rows, `results/e7/E7_tables.md`), for the open questions below.** 10 sites, 20
rounds, bytes per round as a multiple of the bare weights:

| Model | classical | default | default, ML-DSA-44 | default, updates not signed one by one |
|---|---|---|---|---|
| `mlp_p64` (59) | 2.91 | 16.66 | 12.89 | 9.33 |
| `vqc` (64) | 2.57 | 15.24 | 11.77 | 8.50 |
| `mlp_p3000` (3,000) | 1.04 | 1.31 | 1.23 | 1.16 |
| `mlp_large` (70,152) | 1.00 | 1.01 | 1.01 | 1.01 |

The overhead follows the model's size, not whether it is quantum. In absolute terms it is small: a whole `vqc` run under
`default` sends 1.66 MB, against 112 MB for `mlp_large` with no protection. *Proposal (Sheghaf), to decide at a sync:*
question 1, keep signing the updates, since the saving is about 35 KB per round and a signature is what shows later
which site sent a stored update; question 2, our own loop over `link.py`, as built; question 3, one connection per run,
as built (a reconnect every round would add 9.4 KB per site).

**Open questions (E7 design, with Nouran):** (1) sign the sites' updates as well, or only the server's
global and final models? The channel already authenticates every message; signatures add provenance, and
dropping them for updates halves the signature bytes. (2) How Flower carries the channel: `Link` payloads
inside Flower messages, or our own server loop over `link.py`. (3) One connection per run, or a reconnect
every round (+9.4 KB each time).

**Revisit if:** NIST or liboqs change ML-KEM / ML-DSA, a flaw is published in either, or E7 shows the bytes
matter (then ML-DSA-44, or signing global models only).

---

## Phase 0 amendments — 16 Nov 2026

**Owners:** all four · **Status:** proposed in the pull request "Interface change: Phase 0 amendments
(INTERFACES 2.0.0)"; accepted when Ganna, Kareem, Sheghaf and Nouran have approved it.

**What stands.** Nothing in the Phase 0 engineering core is redone: the environment and lock file (D5),
CI, the simulator (D1), threads (D2), batched FedAvg (D3), per-sample gradients (D4), circuit version 2
(D6), the CNOT chain (D7) and the post-quantum channel (D15).

**Why anything changes.** Three facts about CICIoT2023 that Phase 0 did not use:
- The dataset paper (Neto et al., Sensors 2023, https://www.mdpi.com/1424-8220/23/13/5941): each attack
  was run as one experiment and all traffic captured during it carries that attack's label; benign
  traffic is one 16-hour capture; features are averages over windows of 10 packets (100 for DDoS, DoS
  and Mirai). So the numbered files of one attack are pieces of **one** run, and a split by file still
  trains and tests on the same run.
- A public audit of the dataset
  (https://github.com/Mohammed-Baqir/Deep-Network-Intrusion-Detection-through-Data-Engineering) reports
  that `IAT` takes values tied to a per-campaign constant and alone separates DDoS from DoS (AUC 0.998),
  and that 5-class macro-F1 falls from about 0.93 to about 0.33 on an independent capture campaign
  (CICIoMT2024). Task DATA-1 replicates the `IAT` finding on our files before D9.
- Our own Phase 0 cleaning (v0) capped, de-duplicated and shuffled the rows before any split and kept
  neither file name nor row order, so no leakage-free split could be built from it.

| # | Phase 0 item | Amendment | In this repository |
|---|---|---|---|
| 1 | Cleaned file v0 (`ciciot2023_pcapcsv_clean.parquet`) | **Retired.** Replaced by cleaner v1: row order kept, `file` / `row_index` / `row_id`, duplicates marked (`dup_group`) not deleted, conflicting labels marked, even sampling with a stored `sample_rate` | `fqml/data/clean_ciciot2023_v1.py`, `tests/test_clean_v1.py`; `interim` fingerprint marked retired in `data/checksums.json` |
| 2 | Spike S5 scores (0.465 / 0.762) and the old run matrix | **Not valid** as results (note under D7); the run matrix is replaced by the E0 version 2 matrix (protocols A / B / C, 5 folds × 3 seeds) | Notes under D3 and D7; `results/spikes/README.md` |
| 3 | `INTERFACES.md` 1.1.0 | **2.0.0:** new data columns, fold manifests, run ID with protocol and fold, model size setting, `entangler="none"` with `readout="linear"`, sites split and local-only mode (signatures) | `docs/INTERFACES.md`, `fqml/data/folds.py`, `fqml/quantum/layout.py`, tests |
| 4 | "Seeds 0, 1, 2 on one split" | **5 folds × 3 seeds**, the fold is the unit of comparison; run ID `E{n}-{dataset}-{model}-{variant}-{protocol}-f{fold}-s{seed}` | `fqml/utils/run_id.py`, `tests/test_run_id.py` |
| 5 | Label map (8 families) | Stays primary. A 7-class variant with DDoS and DoS merged (`c7m`) is available; whether it is reported is D17 | `fqml/data/label_maps/` |
| 6 | MatchedMLP at the VQC's parameter count only | **MLP size ladder:** the VQC's count, then 128, 256, 512, 1,000, 3,000 parameters; result reported as the VQC's classical-equivalent size | `fqml/models/sizes.py`, `fqml/models/mlp.py` |
| 7 | Dataset list | CICIoMT2024 added as the independent test set; order CICIoT2023 → CICIoMT2024 → CICIDS2017; Edge-IIoTset and UNSW-NB15 stay fingerprinted and unused | `docs/DATASETS.md` |
| 8 | FedAvg equivalence test on random numbers only | Also on traffic-like data (CI) and on real rows (when the cleaned file is present) | `fqml/fl/equivalence.py`, `tests/test_fedavg_real_data.py` |

**Found while making the amendments.**
- **The entanglement-free control needed its own readout.** With the D6 readout (output k reads one
  qubit) and no CNOTs, every output sees exactly one feature: for 8 classes, class k sees only feature k;
  for the binary task 42 of the 48 angles and 7 of the 8 features never reach the output. Such a control
  would lose for lack of inputs, not for lack of entanglement, so "the VQC beats it" would prove nothing.
  Fix: `readout="linear"` (every output a trained weighted sum over all 8 qubits). The control is
  `entangler="none", readout="linear"` (`vqc_noent`), compared with `entangler="chain", readout="linear"`
  (`vqc_lin`, 57 / 120 parameters): only the CNOTs differ. Checked: with the linear readout both have
  0 dead angles and all 8 features reach every output (`tests/test_torch_sim.py`). The main model `vqc`
  keeps the D6 readout (50 / 64 parameters). E0 core comparison grows from four models to five.
- The number D15 was planned for the merged DDoS + DoS decision but was already taken by the post-quantum
  channel. That decision is **D17**.
- `experiments/run_matrix.py`, named in the plan as the home of the old run matrix, was never committed;
  only `spikes/s2_round_time.py` refers to its output.

**Revisit if:** the file inventory (task DATA-1) shows the numbered files of an attack are separate
recordings and not pieces of one run. Protocol A still holds then, and a split by file becomes a fourth
check.

---

## D8 — CICIoT2023 cleaned with cleaner v1: every row kept, duplicates and conflicts marked

**Date:** 17 Nov 2026 · **Owner:** Ganna (data) · **Status:** accepted 19 Nov 2026 at SYNC-1 (all four), with the settings below (run by
Nouran on 17 Nov).

**Decision.** `python -m fqml.data.clean_ciciot2023_v1 --per-label-cap 0 --conflicts keep` on the 309
per-capture CSV files (`raw/ciciot2023` fingerprint checked: 310/310 files match).
- `--per-label-cap 0`: no attack type is thinned. Thinning before the split would thin the test blocks too;
  sub-sampling is done per fold, on the training side only (INTERFACES 1.2). Every `sample_rate` is 1.0.
- `--conflicts keep`: identical feature rows with different labels stay, marked in `conflict`. Every test
  score is also reported on rows with `conflict == 0` (see below).

**Result** (`results/data_reports/ciciot2023_clean_v1.json`; output fingerprinted as `interim/ciciot2023_v1`):

| | Rows |
|---|---|
| Raw | 46,776,700 |
| Removed (NaN or ±inf) | 1,040 |
| Written | 46,775,660 |
| Distinct feature rows | 20,358,149 (56.5% of rows are surplus copies; **61.1% of rows have at least one exact copy**, corrected by DATA-4) |
| In cross-family conflicts (`conflict == 2`) | 14,217,879 (30.4%) |
| … of which benign vs attack | 30,988 (0.07%) |
| In same-family conflicts (`conflict == 1`) | 557,569 (1.2%) |

- 37 of the 46 standard features are present in every file. The per-capture CSVs have **no timestamp
  column**, so protocol A assumes the row order inside a file is the recorded order (the dataset paper
  extracts features window by window from each capture). `IGMP` and `Time_To_Live` are present but not
  used; `Time_To_Live` is very likely the merged CSV's `Duration` (TTL). Whether it is added goes with D9.
- **The cross-family conflicts are almost entirely DDoS against DoS.** Rows in such conflicts: DDoS
  10.2 M of 34.0 M (30%), DoS 3.95 M of 7.8 M (**50%**); every other family under 1%, except Spoofing
  (5%, MITM-ArpSpoofing 7%). The affected types are the matching floods: DDoS-SYN/UDP/TCP/SynonymousIP
  (54–65%) and DoS-SYN/UDP/TCP (40–63%). In these 37 features half of all DoS rows are byte-identical to
  DDoS rows, so no model can separate them. This is the evidence for D17 (7-class variant `c7m`).
- **Benign against attack is clean:** only 30,988 rows (0.5% of benign) share their values with an attack
  row, so the binary task is not affected.
- **Duplicates sit in the big floods** (DDoS 56–74%, DoS 42–57%); benign, the small attack types and
  Mirai have 0–11%.

**Consequences.**
- Every test score is reported three ways: all test rows; rows without an exact twin in training
  (INTERFACES 1.2); rows with `conflict == 0`. For the 8-class task the data quality report (DATA-4) adds
  the **best score any model could reach** given the conflicts (each conflict group predicted as its most
  common label).
- D17 is taken on 23 Nov with this evidence and Checkpoint 1.

**Revisit if:** a timestamp source for the rows is found (then protocol A checks the order instead of
assuming it), or D9 adds `Time_To_Live` (then the cleaner is re-run with it and this table is redone).

---

## Checkpoint 1 — what it measured (17–18 Nov 2026)

XGBoost with fixed settings (`fqml/eval/checkpoint1.py`, task DATA-5), trained on at most 50,000 rows per attack
type from the training side, scored on **validation blocks only** (test blocks unused), fold 0, seed 0.
Results: `results/checkpoint1.json` (8 settings) and `results/checkpoint1_fpr.json` (3 weightings with
fixed-alarm-rate scores). One fold and one seed: differences under about 0.005 are noise; the decisions below
rest on larger ones. D8a, D9, D11 (part 1) and D17 are taken from it.

| Split / features (balanced weighting) | 8-class macro-F1 | 7-class (`c7m`) | Binary F1 |
|---|---|---|---|
| Random row split, all features | 0.628 | 0.667 | 0.996 |
| Random row split, no IAT | 0.626 | 0.665 | 0.996 |
| Protocol A, gap 0, all / no IAT | 0.571 / 0.574 | 0.613 / 0.616 | 0.995 |
| Protocol A, gap 100, all / no IAT | 0.575 / 0.573 | 0.615 / 0.615 | 0.995 |
| Protocol A, gap 1000, all / no IAT | 0.576 / 0.573 | 0.617 / 0.615 | 0.995 |

**Protocol B (unseen attack type), all 5 folds** (`results/checkpoint1_protocol_b.json`; sqrt weighting,
no IAT; manifest `data/folds/ciciot2023_B.json`). Scored on each fold's validation types, which the model
never saw in training:

| Fold | Unseen types in validation | Detected at 1% FPR | at 0.1% FPR | Right family, 8-class | Right family, 7-class |
|---|---|---|---|---|---|
| 0 | 8 (incl. DDoS-UDP, DoS-TCP, DNS_Spoofing) | 98.0% | 97.8% | 60.2% | 98.1% |
| 1 | 6 (incl. DDoS-TCP, DoS-SYN, SqlInjection) | 99.2% | 99.0% | 73.5% | 99.4% |
| 2 | 5 (incl. DDoS-PSHACK, DoS-HTTP, XSS) | 99.0% | 98.8% | 90.5% | 98.1% |
| 3 | 4 (incl. DDoS-SYN, DDoS-ACK_Fragmentation) | 99.9% | 99.9% | 30.9% | 93.6% |
| 4 | 9 (incl. DDoS-ICMP, DoS-UDP, MITM) | 97.2% | 97.0% | 57.0% | 98.4% |
| **Mean** | | **98.7%** | **98.5%** | **62.4%** | **97.5%** |

- **Unseen attacks are detected:** 98.7% raise an alarm at 1% false positives, about the same as seen attacks
  under protocol A (98.3%).
- **Almost every family error on an unseen type is DDoS vs DoS:** merged, 97.5% get the right family. Every
  held-out DoS type is called DDoS (DoS-TCP, DoS-SYN, DoS-HTTP, DoS-UDP: 99.2–99.8% to DDoS). This is more
  evidence for D17.
- **Other failures:** DDoS-ACK_Fragmentation 97% to Mirai; DNS_Spoofing 0% right family in fold 0, where all of
  Spoofing is held out (expected); the small Web and BruteForce types 13–59%.
- **Limit:** detection is counted over rows, so the large floods dominate it. Detection per attack type,
  averaged over types, is required in the metrics module (EVAL-1) so the small types count.

Scores without twin rows move by at most 0.003; scores without conflict rows are 0.008–0.019 higher in every
setting alike. Neither changes a conclusion.

---

## D8a — Evaluation protocol A: 5 time-blocked folds, gap 100 rows

**Date:** 18 Nov 2026 · **Owners:** Ganna + Nouran; all four approve · **Status:** accepted 19 Nov 2026 at SYNC-1 (all four); the manifest is
`data/folds/ciciot2023_A.json`.

**Decision.** `data/folds/ciciot2023_A.json`, built by `python -m fqml.data.folds build-a --gap 100`: every attack
type (and the benign capture) in recorded order cut into 5 blocks; fold k tests on block k, validates on block
k+1, trains on the rest; 100 rows dropped at every boundary between blocks of different roles (reduced to at
most 10% of a block for Recon-PingSweep 45, Backdoor_Malware 64, XSS 76, Uploading_Attack 25). Per fold about
28.06 M training, 9.35 M validation and 9.36 M test rows; every row is a test row exactly once.

**Why, with the measurement.**
- **The gap is large enough:** 8-class macro-F1 0.571 / 0.575 / 0.576 with gap 0 / 100 / 1,000. The score does
  not fall as the gap grows, so neighbouring rows across a boundary do not leak.
- **Protocol A is needed:** the random row split scores 0.628, protocol A 0.575 (−0.053, about 9% relative);
  7-class 0.667 → 0.615. Most of the drop is a real change over time that a random split hides: under
  protocol A **32% of DoS-UDP_Flood validation rows are predicted Mirai** (196,717 rows; 258 under the random
  split), and Mirai F1 falls from 0.998 to 0.840.
- The binary task hardly moves (F1 0.996 → 0.995); see D11 for how it is judged.

**Protocol B** is built too (`data/folds/ciciot2023_B.json`, `python -m fqml.data.folds build-b --gap 100`):
inside every family with 2+ types, the types are dealt into 5 groups; fold k tests on group k and validates on
group k+1, both never seen in training; benign and DictionaryBruteForce are split in time as in protocol A.
**Still open:** protocol C (CICIoMT2024), task DATA-8b.

**Revisit if:** another fold or seed shows the score still falling between gap 100 and 1,000.

---

## D9 — IAT is dropped from every feature set

**Date:** 18 Nov 2026 · **Owners:** Ganna + Nouran · **Status:** accepted 19 Nov 2026 at SYNC-1 (all four). Addition on `Number` (below)
accepted by all four in the approvals PR, Dec 2026.

**Decision.** `IAT` is never a model input. 36 features remain (37 standard features of cleaner v1 minus IAT).

**Why, with the measurement.** With and without IAT, 8-class macro-F1 differs by at most 0.003 in every split
(random 0.628 / 0.626; protocol A gap 0 0.571 / 0.574, gap 100 0.575 / 0.573, gap 1,000 0.576 / 0.573), in both
directions, and binary F1 is the same. Dropping it removes a feature a public audit ties to the capture setup,
at no measured cost.

**Flag for DATA-4:** XGBoost puts 40–47% of its importance on `Number` in every run. In CICIoT2023 this column
probably reflects the packet-window size (100 packets for DDoS, DoS and Mirai, 10 for the rest), which would
make it a shortcut like IAT. The window-size screen in DATA-4 checks it before the top-8 features are chosen.
`Time_To_Live` stays unused (D8).

**Revisit if:** the window-size screen finds that `Number` (or another feature) is a shortcut; then this entry
gains that feature and Checkpoint 1 is re-run without it.

**Addition (proposed 24 Nov 2026 from DATA-4; Owners Ganna + Nouran; accepted by all four in the approvals PR, Dec 2026):
`Number` is dropped as well.** 35 features remain; DATA-6 chooses the top 8 from them.
- **Why:** DATA-4's window-size screen (`results/data/ciciot2023_quality_v1.md` §5) shows `Number` is the
  packet-window size: 100 in 99.1–99.9% of the rows of every 100-packet attack type (DDoS, DoS, Mirai, even the
  slow DDoS-SlowLoris) and 10 in 99.9–100% of the other families' rows. It separates the two window sizes
  perfectly (balanced accuracy 1.000) and says nothing about families that share a window size. A deployed
  detector uses one window size, so a model that uses `Number` learns how CIC recorded each attack. This matches
  Checkpoint 1, where XGBoost put 40–47% of its importance on it.
- **Cost:** none at the row level: dropping it merges no rows (13,923,837 distinct rows with and without it), and
  every ceiling and twin share is unchanged (DATA-4).
- **Measured 24 Nov** (Checkpoint 1's XGBoost, `sqrt` weighting, fold 0, validation blocks,
  `results/checkpoint1_no_number.json`), 36 features → 35 without `Number`:
  - protocol A: 8-class macro-F1 0.607 → 0.587, 7-class 0.642 → 0.624, attack recall at 1% / 0.1% FPR
    0.983 / 0.979 → 0.975 / 0.952. Other traffic features take over (`Protocol Type`, `Tot sum`, `Min`).
  - **protocol B (unseen attack types): attack recall at 1% FPR 0.980 → 0.519, at 0.1% FPR 0.977 → 0.495,
    ROC-AUC 0.994 → 0.946**, while the family assignment (60.2% / 98.1% for 8 / 7 classes) and the recall at the
    default threshold (99.5%) do not change.
  - **Reading:** with `Number`, any 100-packet-window recording looks like an attack, so unseen DDoS / DoS / Mirai
    types were "detected" by the recording setting. Checkpoint 1's 98.7% unseen detection (protocol B) was
    mostly this shortcut; without it, about half of the unseen-type rows are caught when false alarms are held
    at 1%. This is the strongest reason to drop `Number`, and E0 results under protocol B are expected far below
    the Checkpoint 1 figure.

**Shortcut rule (3 Dec 2026, Nouran; written down before the `Tot sum` check results were read).** "A feature is
dropped as a window-size shortcut if (1) alone it separates the 100-packet-window families (DDoS, DoS, Mirai)
from the 10-packet ones nearly as well as `Number` did, and (2) removing it sharply lowers unseen-type detection
under protocol B while protocol A barely changes. If only one holds, the feature is kept and named as a
limitation in the E0 report."
- **Made exact (3 Dec 2026, Nouran; before the check's results were read):** "nearly as well" = single-feature
  separation within 0.10 of `Number`'s (≥ 0.90 on the DATA-4 measure, |AUC − 0.5| × 2); "sharply" = unseen-type
  detection at 1% FPR under protocol B falls by ≥ 0.10 while protocol A 8-class macro-F1 changes by ≤ 0.03
  (`Number`: B 0.98 → 0.52, A 0.607 → 0.587). The DATA-4 separation values (§5: `Number` 0.999, `Rate` 0.810,
  `Tot sum` 0.778) were already known when the rule was written. Of the check itself, one value had been seen
  before this line: `Rate`'s separation on protocol B fold 0's training rows (0.861), from a log tail while
  confirming the job had started.
- **Outcome (3 Dec 2026, Nouran): `Tot sum` and `Rate` are kept; neither part of the rule holds for either. Both
  are named as a limitation in the E0 report, with the check's numbers.** Check: fold 0, seed 0, validation
  blocks only, XGBoost N = 5,000 with the settings of E0's protocol A fold 0 tuning, DATA-6 refitted without the
  removed features (top 8 re-chosen); Slurm job 684 at `main` 948804e
  (`results/checks/totsum_f0/` on the workstation).
  - Part (1), separation of the 100- vs 10-packet windows (threshold 0.90; `Number` 0.999): `Tot sum` 0.778
    (DATA-4), 0.756 (A fold 0 training rows), 0.840 (B); `Rate` 0.810, 0.811, 0.861.
  - Part (2), removing `Tot sum` (then `Tot sum` and `Rate`):

    | Features | Inputs | A 8-class macro-F1 | B unseen-type detection at 1% FPR |
    |---|---|---|---|
    | top 8 | as now | 0.531 | **0.974** |
    | top 8 | without `Tot sum` | 0.461 (−0.070) | **0.787** (−0.188) |
    | top 8 | without `Tot sum` and `Rate` | 0.451 (−0.080) | **0.492** (−0.482) |
    | all | as now | 0.586 | 0.459 |
    | all | without `Tot sum` | 0.508 (−0.078) | 0.454 (−0.005) |
    | all | without `Tot sum` and `Rate` | 0.484 (−0.102) | 0.466 (+0.007) |

    Protocol A changes by more than 0.03 in every case, and with all 35 features protocol B does not fall, so
    part (2) does not hold either. `Rate` was removed only together with `Tot sum`.
  - **The limitation to state in the E0 report:** with the top 8, detection of unseen attack types under
    protocol B depends on these two window-correlated volume features: 0.974 → 0.787 without `Tot sum` →
    0.492 without both (fold 0, validation). With all 35 features it does not (0.459 → 0.466). The
    protocol B sensitivity check (`docs/PREREG_E0.md` §7, 3 Dec) measures this for the six core models.

---

## D11 (part 1) — Class weighting and training sample, the same for every model

**Date:** 18 Nov 2026 · **Owner:** Nouran · **Status:** accepted 19 Nov 2026 at SYNC-1 (all four). Part 2 (tuning per fold, VQC
depth, MLP size ladder, training-sample size) is the next entry.

**Decision.**
- **Training sample:** at most N rows per native attack type, spread evenly over time inside that fold's training
  blocks (`fqml.data.rows.cap_per_label`). N is set per model in part 2 (Checkpoint 1 used 50,000).
- **Weighting:** each row weighs ∝ 1/√(count of its family in the training sample), mean 1: the rule of the
  shared training loop (`fqml.train.loop.class_weights`). The same for XGBoost, the MLPs and the VQC.
- **How the binary task is judged:** attack recall at a fixed false-positive rate (0.1% and 1%; threshold set on
  the validation block, scored on the test block) and ROC-AUC. Binary F1 and the false-positive rate at the
  default decision are reported but never used to judge.

**Why, with the measurement** (protocol A, gap 100, all features):

| Weighting | 8-class F1 | 7-class F1 | Web F1 | BruteForce F1 | FPR at default decision | Attack recall at 1% FPR | at 0.1% FPR | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| balanced (equal family weight) | 0.575 | 0.615 | 0.10 | 0.08 | 33.2% | 0.983 | 0.981 | 0.997 |
| **sqrt** | **0.607** | **0.642** | 0.20 | 0.16 | 39.8% | **0.983** | **0.980** | **0.997** |
| none | 0.613 | 0.645 | 0.25 | 0.24 | 52.2% | 0.983 | 0.980 | 0.997 |

- **The binary task does not depend on the weighting.** At a fixed alarm rate all three are the same (recall
  0.983 at 1% FPR, 0.980–0.981 at 0.1%, ROC-AUC 0.997). The 33–52% false-positive rates at the default decision
  come from the class mix of the training sample: sampling per attack type gives Recon (5 types) about 4× the
  rows of benign (1 type), so benign rows are pushed to Recon. That is a threshold effect, not model quality,
  and it is why the binary task is judged at a fixed alarm rate.
- **The multi-class task does depend on it:** macro-F1 moves by up to 0.04, as much as the whole random-vs-A
  effect. So the weighting is fixed once for all models. `sqrt` is chosen because it is the rule every PyTorch
  model already trains with; `none` is 0.006 higher on this one fold, which is within noise.

**What still fails (per attack type, `sqrt`):** DDoS-UDP / TCP / SYN floods (34–69% recall, mostly to DoS),
DoS-UDP_Flood (32% to Mirai), DoS-SYN (46% to DDoS); SqlInjection (6%, to Recon), DictionaryBruteForce (23%),
the other Web types (38–52%); benign 60% (33% to Recon). The remaining types are at 74–100%; the ICMP /
RSTFIN / PSHACK / fragmentation floods and all Mirai types are above 99%.

**Revisit if:** part 2 changes the training sample (for example a per-family cap), or other folds show `none`
clearly above `sqrt`.

---

## D11 (part 2) — Tuning, VQC depth, size ladder and training-sample size: the same rules for every model

**Date:** 21 Nov 2026 · **Owner:** Nouran · **Reviewer:** Ganna · **Status:** accepted by all four in the approvals PR, Dec 2026. Fixed before
any E0 run, together with `docs/PREREG_E0.md` (EXP-1).

**Decision.**
- **Models trained:** 8-class only. The 7-class and binary results are computed from the 8-class predictions
  (D17; PREREG_E0 §2), so no separate 7-class or binary models are trained for E0.
- **Tuning budget:** 12 trials per model per fold, for every model. The trial settings are drawn by random search
  with a seed derived from the model name (`experiments/make_tuning_configs.py`) and committed in
  `configs/tuning/<model>.yaml` before any E0 run; `tests/test_tuning_configs.py` fails if a file differs from
  what the generator produces. Every fold tries the same 12 settings and keeps the one with the best 8-class
  macro-F1 on **its own validation block**; test blocks are never used.
- **Seeds:** trials run with seed 0; the chosen setting is then trained with seeds 1 and 2 (the seed-0 trial run
  is reused: training is deterministic, H-10).
- **Protocol B:** no new tuning. Each model uses the setting chosen most often across the five protocol A folds
  (ties: best mean validation score), trained with seeds 0, 1, 2 on every protocol B fold.
- **Search spaces** (fixed settings in brackets):

  | Model | Tuned | Fixed |
  |---|---|---|
  | `vqc`, `vqc_lin`, `vqc_noent` | learning rate, log 1e-3 to 1e-1 | 3 layers, batch 256 |
  | MLP ladder (`mlp_p64` … `mlp_p3000`), RFF | learning rate, log 1e-4 to 3e-2; weight decay {0, 1e-5, 1e-4} | width per rung; RFF frequencies ≤ 3; batch 256 |
  | MLP-large | as the ladder, plus dropout {0, 0.1} | 2 × 256 hidden; batch 256 |
  | Logistic regression | C, log 1e-4 to 1e2 | max 1,000 iterations |
  | XGBoost | max depth {4, 6, 8, 10}; learning rate, log 0.03 to 0.3; subsample and column sample, 0.6 to 1; min child weight, log 1 to 10 | up to 1,000 trees, early stop after 50 rounds on the validation block, `hist` |
  | Random Forest | max depth {none, 16, 32}; max features {sqrt, 0.3, 0.5}; min samples per leaf {1, 5, 20} (12 distinct cells of the 27) | 300 trees |

- **Early stopping** (every PyTorch model): at most 100 epochs, patience 10 epochs, the best epoch's weights are
  kept (H-10). Early stopping scores a **fixed validation sample**: at most 2,000 rows per attack type, spread
  evenly over time, the same rows for every model. Choosing the best trial and setting the
  decision thresholds (D11 part 1) use the **full** validation block.
- **VQC depth:** 3 layers for every E0 VQC. Side check: `vqc` at 2 and 4 layers, protocol A, 5 folds, seed 0,
  with the 3-layer tuned settings; reported, never used to decide.
- **Size ladder:** 64 (`mlp_p64`, = `vqc`), 120 (`mlp_p120`, = `vqc_lin` and `vqc_noent`), 128, 256, 512, 1,000
  and 3,000 parameters (8 inputs, 8 outputs; widths move in steps of 17, so the actual count is logged).
- **Training sample per attack type** (`cap_per_label`, D11 part 1):
  - **N = 5,000** for every model in the six comparisons and on the ladder: `vqc`, `vqc_lin`, `vqc_noent`,
    the MLP ladder and RFF (about 150,000 rows per fold);
  - the reference models (XGBoost, Random Forest, MLP-large, logistic regression) at **both N = 5,000 and
    N = 50,000**, so the effect of more data is shown separately from the model;
  - side check: `vqc` and `mlp_p64` at N = 20,000, protocol A, 5 folds, seed 0, the N = 5,000 tuned settings.
- **Attack types with fewer than 5,000 training rows** (protocol A, the training block of each fold, counted with
  `cap_per_label` over folds 0–4; review 3 Dec). At N = 5,000 these 7 types enter with all the rows they have:

  | Attack type | Family | Training rows per fold | Share of the family's training rows |
  |---|---|---|---|
  | Uploading_Attack | Web | 701–727 | 5.0% |
  | Recon-PingSweep | Recon | 1,267–1,313 | 6.0–6.2% |
  | Backdoor_Malware | Web | 1,803–1,867 | 12.9% |
  | XSS | Web | 2,155–2,232 | 15.4–15.5% |
  | SqlInjection | Web | 2,946–3,047 | 21.1% |
  | CommandInjection | Web | 3,045–3,146 | 21.8% |
  | BrowserHijacking | Web | 3,315–3,416 | 23.7% |

  **How the 1/√(family) weights treat them:** the weight is set per family, not per attack type, so every row of
  a family weighs the same (per row, mean 1 over the 8 families: Web 0.91–0.93 and Recon 0.75 in every fold;
  DDoS 0.45 in fold 0, with 60,000 rows). Web as a whole (13,966–14,435 rows) is lifted against the large
  families, but inside Web nothing makes up for a small type's missing rows: Uploading_Attack carries 5% of
  Web's training weight and BrowserHijacking 24%. The 8-class task only asks for the family, so these types are
  judged through Web and Recon; the per-type detection results (D17) show how each one fares.

**Why.**
- **Fairness comes from an equal, pre-committed budget.** Every model gets the same number of trials, the same
  data, the same early-stopping rule and the same selection metric; the trials exist in the repository before any
  result does.
- **N = 5,000 is the same for every compared model, so the comparison is fair.** The VQCs, the MLP ladder and
  RFF all train on the same rows, so a difference between them comes from the model, not from the data. Whether
  the ranking depends on N is tested, not assumed: the N = 20,000 side check retrains `vqc` and `mlp_p64` on four
  times the rows, and the reference models at N = 50,000 show what more data gives a classical model.
- **Batch 256:** Q-1 measured the same T4 time per step at small batches (`results/spikes/Q1_shots.json`), so
  256 makes VQC epochs about 4× faster; it is fixed for every PyTorch model.
- **A fixed validation sample for early stopping:** scoring all ~9.35 M validation rows after every epoch would
  take longer than the training itself.

**Revisit if:** the N = 20,000 side check changes the ranking of `vqc` and `mlp_p64`; the measured run time is far
from the estimate (H-10 / EXP-0); or a model's chosen setting lies at the edge of its search space in most
folds (the space is then widened for every model of that family, before the test blocks are scored).

---

## D13 — DP-SGD settings: privacy unit, δ, batch sampling, accountant, clip norm

**Date:** 24 Nov 2026 · **Owner:** Nouran (privacy) · **Reviewer:** Kareem · **Status:** accepted by all four in the approvals PR, Dec 2026, with Kareem's two changes (below).
Used by PRIV-2 (`fqml/privacy/dpsgd.py`), PRIV-3 and the privacy pilot PRIV-4.

**Decision.**
- **Privacy unit in Phase 1: one row** (one 10- or 100-packet feature window). The released CICIoT2023 has no
  device, host or address column, so a centralised run cannot account per device. **Every Phase 1 ε is
  example-level only; no device- or site-level claim is made in Phase 1.** Device- or site-level privacy comes with
  the federated phase (client-level DP on FedAvg, the unit set in `docs/THREAT_MODEL.md`).
- **δ = 1e-6** for every Phase 1 DP run. It must stay below 1 / n_train: at N = 5,000 rows per attack type
  (D11 part 2) n_train ≈ 150,000, so 1 / n ≈ 6.7e-6. A run with more than 1,000,000 training rows uses δ = 1e-7.
- **Batch sampling: Poisson.** At every step each training row is included independently with probability
  q = B / n, expected batch B = 256 (D11 part 2). The accountant's guarantee assumes this; shuffled fixed-size
  batches would not match it.
- **Accountant:** Opacus 1.6.0's RDP accountant (`opacus.accountants.RDPAccountant`, in the lock file), with the
  PRV accountant reported beside it as a cross-check. The noise multiplier σ is calibrated for the target ε at
  the run's maximum number of steps (100 epochs, D11 part 2); a run that stops early reports the smaller ε of the
  steps it actually took.
- **Clip norm C = 1.0** for every model in PRIV-4, not tuned on private runs (tuning on private runs spends
  privacy that no accountant here counts). Learning rate: the model's non-private tuned setting.
- **ε targets for PRIV-4:** ∞ (no noise, no clipping), 8, 4, 1.

**Why.** These are the standard choices that make the reported ε mean what it says: Poisson sampling matches the
accountant, δ well below 1/n rules out the trivial "release one row" mechanism, and a fixed clip norm avoids
unaccounted tuning. Q-1 measured per-sample gradient norms of the VQC at p50 1.34 and p99 2.78 on synthetic
inputs, so C = 1 clips about half of the samples; Q-1b re-measures this on real rows.

**Revisit if:** PRIV-3 finds the accountant and Opacus disagree; Q-1b on real rows shows C = 1 clips almost every
sample (then C is set once, for every model, from the non-private median per-sample norm, before PRIV-4 runs).

**Review (Kareem, reviewer, 29 Nov 2026): approve with two changes.**
1. **Group-privacy wording.** "Protected only at group level (roughly k·ε)" gives a number that cannot be computed:
   the data has no device column and 61.1% of rows have at least one exact copy (D8), so k is unknown and very
   large. *(Number corrected 4 Dec 2026: the review said "56.5% of rows have an exact copy", which is the share of
   surplus copies; DATA-4.)*
   Replace with: *"Every Phase 1 ε is example-level only; no device- or site-level claim is made in Phase 1."*
   This answers what `docs/THREAT_MODEL.md` §4 leaves to D13: which guarantee is claimed.
2. **One canary set for PRIV-3 and PRIV-5.** `docs/PREREG_MIA.md` now uses the uniform random canaries of
   `fqml/privacy/audit.py` as its primary canaries (#45). Requested: an option in `make_canaries` to draw canaries
   from given training rows, for the secondary (in-distribution) canaries of PREREG_MIA.

**Both changes applied (Nouran, 3 Dec 2026).** (1) The privacy-unit bullet above now uses Kareem's wording.
(2) `make_canaries(..., rows=, labels=, return_index=)` draws m distinct given rows, each with a uniformly random
wrong label, included with probability 1/2 as before; the uniform canaries are unchanged draw for draw
(`tests/test_priv3.py`: `test_canaries_from_given_rows`, `test_canaries_from_rows_reject_bad_input`,
`test_uniform_canaries_unchanged_by_rows_option`).

Status: accepted by all four in the approvals PR, Dec 2026, with both changes applied.

**Equivalence checks use the mean over seeds (Kareem, #68 review, 4 Dec 2026).** A check that our DP-SGD and
Opacus train equally well compares the **mean over seeds** of the paired difference (same seed, same rows,
same settings), reported with its 95% interval, not a single seed's difference. The tolerance stays as
pre-specified (8-class macro-F1 within 0.05). The per-seed spread is large: at ε = 8 the SD of one seed's
gap is 0.040 (25 seeds), so one seed can miss 0.05 by chance. This applies to checks specified from 4 Dec on.
**PRIV-3 check 1 is not re-scored.** It was pre-specified on one seed, and its verdict stays False at ε = 8
(gap 0.052, job 701). The 25-seed follow-up (mean gap +0.003, 95% CI [−0.014, +0.020];
`experiments/priv3_followup/`) is reported beside it, not in its place. **Reported ε are RDP, not PRV.**

---

## E5 — Shots: exact training, shot evaluation for every VQC, and a shot-trained subset

**Date:** 24 Nov 2026 · **Owners:** Nouran + Sheghaf · **Status:** proposed by Nouran from Q-1;
accepted by all four in the approvals PR, Dec 2026.

**Decision.**
- **E0 trains every VQC exactly** (exact `<Z>`, backpropagation), as the D11 part 2 cost estimate assumes.
- **Every trained VQC is also scored with 1,024 shots at test time** (`TorchVQC(..., shots=1024)` in eval mode,
  fixed `shot_generator` seed per run). Reported beside the exact scores; the six comparisons in PREREG_E0 use the
  exact scores.
- **Shot-trained subset:** `vqc` and `vqc_lin` trained with 1,024 shots and parameter-shift gradients
  (`shot_grad="shift"`), protocol A, 5 folds, seed 0, each with its exact run's tuned setting. Compared with exact
  training on the same folds (paired, reported, not one of the six comparisons). About 30 minutes per run on a
  T4, about 5 GPU-hours in total (measured at batch 256, below). Shot-trained VQCs choose their epoch on exact
  validation scores; shots act only in the gradients (`fqml.train.loop._val_macro_f1`, on `main` since #62).

**Why, with the measurement (Q-1, `results/spikes/Q1_shots.json`).**
- Test-time shots cost almost nothing: 0.005 s per batch of 64 on a T4, so scoring every VQC with shots adds no
  run time. It is also what a hardware run (E6) will look like.
- Training with shots is unbiased but noisy: the batch-gradient RMS error is 58% of the gradient at 128 shots and
  21% at 1,024 for `vqc` (51% for the binary model). Whether that costs accuracy is an empirical question; one
  model on 5 folds answers it without multiplying the E0 runs.
- Cost at the E0 batch size (re-measured 24 Nov at batch 256, `results/spikes/Q1_shots_b256.json`): a shot-trained
  step takes 0.080 s against 0.025 s exact (3.1× for `vqc`, 3.2× for `vqc_lin`); test-time shots 0.005 s per batch.
  At batch 64 the two had taken the same time (the GPU was launch-bound); at 256 the 97 circuits per sample start
  to count, but 3× keeps a 5-fold subset of two models affordable.
- The noise constant of the Q-1b note is unchanged at batch 256 (κ = 1.33 for `vqc`, 0.76 `vqc_lin`, 0.64
  `vqc_noent`, 0.50 binary; 1.31 / 0.75 / 0.66 / 0.50 at batch 64), so the shot-vs-DP crossover there holds.

**Revisit if:** the subset shows shot training changes the 8-class macro-F1 by more than 0.01 on average (then the
shot-trained `vqc` is added to the core comparison as a reported model).

---

## D17 — The 7-class task (DDoS and DoS merged) is reported beside the 8-class task

**Date:** 18 Nov 2026 · **Owners:** Ganna + Nouran · **Status:** accepted 19 Nov 2026 at SYNC-1 (all four).

**Decision.** Every E0 setting is scored on both the 8-class task and `c7m` (label-map variant: Benign,
DDoS_DoS, Recon, Web, BruteForce, Spoofing, Mirai). The 8 families stay the primary label map
(INTERFACES 1.1); which task the EXP-1 win rules use is set in EXP-1.

**Why, with the measurement.**
- D8: half of all DoS rows are byte-identical to DDoS rows in the 37 features.
- Checkpoint 1 (protocol A, gap 100, balanced): 33% of DDoS rows are predicted DoS, still 21% on rows with no
  conflict at all. Per attack type the floods that use the same protocol fail (DDoS-UDP 26% recall, DDoS-TCP 39%,
  DDoS-SYN 42%, DDoS-SynonymousIP 39%, all mostly to DoS); merged, DDoS_DoS reaches F1 0.988.
- A distributed and a single-source flood of the same protocol differ in how many machines send, which
  per-window averages cannot see. The 8-class score therefore mixes model quality with a limit of the features;
  the 7-class score removes that limit.

**Revisit if:** a feature that sees the number of sources is added.

---

## D12 — Federated tree models: per-client ensembles now, histogram-based XGBoost only with a federated build

**Date:** 24 Nov 2026 · **Owner:** Kareem · **Status:** accepted by all four in the approvals PR, Dec 2026 (FED-5); reviewer Nouran.

**Decision.**
1. E1 reports XGBoost and Random Forest federated as a **per-client ensemble**: every client trains its own model
   on its own rows, once; the server averages the clients' class probabilities weighted by row count
   (`experiments/fed5_trees.py`, `fed_xgb_ens`, `fed_rf`). No row leaves a client; one round; no new library.
2. Centralised XGBoost stays the **ceiling** (E0), and the gap to it is reported per split.
3. **MLP-large and MLP-3k under FedAvg** are the strong iteratively-trained federated baselines beside the VQC,
   because a one-round ensemble cannot be updated round by round like the other federated models.
4. Histogram-based federated XGBoost (sites send gradient histograms, every site grows the same trees) is **not used
   in Phase 1 or E1**: the pinned wheel is built without it (see below). It comes back only through a requirements
   pull request that adds a federated build, with its own test against central XGBoost.

**Why, with the measurement** (re-run 3 Dec on DATA-6 inputs, `Number` and `IAT` excluded, as D9 and its addition
require: `results/fed5/trees_<P>_f<k>[_s<seed>]_xNumber_d6.json`, protocols A and B, 5 folds × 3 seeds, 30 runs;
`python -m experiments.fed5_trees --summary` → `results/fed5/summary_xNumber_d6.md`). Each fold's DATA-6 top 8,
5,000 training rows per attack type, validation block; 8-class macro-F1, mean ± sd over the 15 runs of each protocol:

| Protocol A | Central XGBoost | Central RF | Fed XGBoost ensemble | Fed RF ensemble | Local-only RF, mean client / worst client |
|---|---|---|---|---|---|
| IID, 50 clients | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.586 ± 0.019 | 0.578 ± 0.019 | 0.555 / 0.538 |
| Sites, 10 × 8 attack types | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.520 ± 0.022 | 0.518 ± 0.026 | 0.327 / 0.244 |
| Whole-family sites, 10 × 3 families | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.431 ± 0.027 | 0.450 ± 0.025 | 0.222 / 0.138 |

- **Protocol A** (paired on fold and seed): the XGBoost ensemble is 0.03 below pooled XGBoost on IID sites (every
  run between −0.02 and −0.04), 0.10 below on the sites split and 0.18 below when sites hold whole families. The RF
  ensemble beats the mean site training alone in 15/15 runs on every split: by 0.02 on IID, by 0.19 on sites and by
  0.23 on whole-family sites, where federation is needed. Under whole-family sites the ensembles catch no DoS row in
  7–8 of 15 runs and no Web row in 4–5: the sites that never saw a family outvote the ones that did. Pooled models
  never lose a family under protocol A.
- **Protocol B** (the validation block holds attack types no site trained on): every model is low, pooled ones
  included (XGBoost 0.396 ± 0.049, RF 0.386 ± 0.066), and the ensembles are within 0.05 of them on every split
  (whole-family sites: XGBoost ensemble 0.400 ± 0.064). The ensemble beats the mean site alone in 14/15 runs on the
  two sites splits and 7/15 on IID. Families never caught (Spoofing in 12 of 15 runs, Mirai in 6) are missed by the
  pooled models too, so they come from protocol B, not from federation. DoS is the exception: on whole-family
  sites the ensembles miss it in 12 of 15 runs, the pooled models in 3–5.
- **First run, kept for the record** (`results/fed5/trees_A_f0.json`, 24 Nov, protocol A fold 0 seed 0, stand-in top 8
  with `Number`): central 0.584 / 0.582, ensembles 0.576 / 0.569 (IID), 0.525 / 0.517 (sites), 0.444 / 0.438
  (whole-family sites). Without `Number` and over 15 runs the ordering is the same; the IID gap is 0.03 instead of
  0.01, and the whole-family gap 0.18 instead of 0.14.
- Histogram-based federation: XGBoost 3.2.0 in the image (`xgboost-cpu`, H-9) reports `USE_FEDERATED: False` in
  `xgboost.build_info()`; `experiments/fed5_xgb_federated.py` (10 site processes and a federated server) stops at
  `assert is_distributed()`. Using it needs XGBoost built with the federated plugin or NVIDIA FLARE.
- Flower's `FedXgbBagging` (every sampled client adds trees to the shared model each round) and `FedXgbCyclic`
  (clients boost in turn) exist and Flower is in the image, but they are not measured here. Bagging run for one
  round is close to the ensemble above.
- Caveats: validation block, 5,000 rows per type, CICIoT2023 only. The decision rests on the ordering of the
  options, which holds in every run, not on the third decimal.

**Revisit if:** a federated XGBoost build is added to the lock file; Flower bagging over several rounds closes the
whole-family gap in a measured run; or the E1 design needs trees updated every round.

---

## D16 — CICIoMT2024 against CICIoT2023: the same 37 features, five shared families, 13 attack types matched by name

**Date:** 3 Dec 2026 · **Owner:** Ganna · **Reviewer:** Nouran · **Status:** accepted by all four in the approvals PR, Dec 2026 (task DATA-8a).

**Decision.**
- **Columns.** CICIoMT2024 (Wi-Fi/MQTT attack CSVs) has all 37 CICIoT2023 cleaner-v1 features under the same
  names, so protocol C uses the same inputs as E0: the 35 features left after D9 (`IAT` and `Number` are never
  model inputs), preprocessed with each fold's CICIoT2023 settings (DATA-6; confirmed by Nouran in the PR #70 review).
  Its 8 extra columns (`Duration`, `Srate`, `Drate`, `IGMP`, `Magnitue`, `Radius`, `Covariance`, `Weight`) are
  dropped: cleaner v1 has none of them (7 are missing from the CICIoT2023 per-capture CSVs, `IGMP` is ignored).
- **Same names do not prove the same computation.** Both datasets come from the same lab, but a feature
  with the same name may still be computed or scaled differently (for example with another packet-window size).
  DATA-9 compares the values of every shared feature on the shared attack types before protocol C relies on it.
- **Labels.** CICIoMT2024 has no label column; the attack type is the file name, as in CICIoT2023. Five families
  are shared: Benign, DDoS, DoS, Recon, Spoofing. 13 CICIoMT2024 types match a CICIoT2023 type by name:

  | Family | CICIoMT2024 type → CICIoT2023 type |
  |---|---|
  | Benign | Benign → BenignTraffic |
  | Spoofing | ARP_Spoofing → MITM-ArpSpoofing |
  | Recon | Recon-OS_Scan → Recon-OSScan · Recon-Ping_Sweep → Recon-PingSweep · Recon-Port_Scan → Recon-PortScan · Recon-VulScan → VulnerabilityScan |
  | DDoS | TCP_IP-DDoS-ICMP → DDoS-ICMP_Flood · TCP_IP-DDoS-SYN → DDoS-SYN_Flood · TCP_IP-DDoS-TCP → DDoS-TCP_Flood · TCP_IP-DDoS-UDP → DDoS-UDP_Flood |
  | DoS | TCP_IP-DoS-SYN → DoS-SYN_Flood · TCP_IP-DoS-TCP → DoS-TCP_Flood · TCP_IP-DoS-UDP → DoS-UDP_Flood |

- **The two types without a counterpart** (decided by the team on 3 Dec 2026 in the team chat, Nouran):
  1. **`TCP_IP-DoS-ICMP` is mapped to the DoS family** (416,292 train / 98,432 test rows). CICIoT2023 has no
     DoS-ICMP type, so it is scored as a DoS type the models never saw, as in protocol B.
  2. **The 5 MQTT types are kept, scored only as attack vs benign** (MQTT-DDoS-Connect_Flood,
     MQTT-DDoS-Publish_Flood, MQTT-DoS-Connect_Flood, MQTT-DoS-Publish_Flood, MQTT-Malformed_Data; 262,938 train /
     63,715 test rows). CICIoT2023 has no MQTT attacks and no MQTT family, so these rows count as attacks in the
     detection scores at the fixed false-alarm rates and are never in the 8- or 7-class scores.
- **Protocol C scores all CICIoMT2024 rows**, CIC's train and test files together: no model trains on CICIoMT2024,
  so CIC's split has no role. This gives 230,339 benign rows instead of the 37,607 in CIC's test files, so the
  false-alarm rates rest on more rows (at 0.1% FPR, about 230 false alarms instead of about 38). All rows per
  family: Benign 230,339; Spoofing 17,791; Recon 131,402; DDoS 5,846,623; DoS 2,222,205 (1,707,481 from the 3
  name-matched types plus 514,724 from `TCP_IP-DoS-ICMP`); MQTT types (attack vs benign only) 326,653; in total
  8,775,013.
- **DATA-8b** (the protocol C cleaner) must use all rows (train and test files) and implement this label map: the 13
  name matches above, `TCP_IP-DoS-ICMP` → DoS, and the 5 MQTT types as attacks for the attack-vs-benign scores only.
- **PREREG_E0 fallback** (protocol C, retrain on DATA-9's feature list): not needed for missing columns, since every
  feature any fold's top 8 can use exists in CICIoMT2024. Whether the features carry over is still DATA-9's check.

**Why, with the measurement** (`results/data/ciciomt2024_d16.md`, built by `scripts/data/d16_table.py`;
fingerprint `raw/ciciomt2024` in `data/checksums.json`).
- 72 CSV files (51 train, 21 test, CIC's own split) and `README.pdf`, 2.28 GB, downloaded 3 Dec 2026. All 72 share
  one 45-column header; every file ends with a newline and its last line has 45 fields (no truncated file).
- 8,775,013 rows (7,160,831 train, 1,614,182 test). Matched types per family, train / test rows: Benign 192,732 /
  37,607; Spoofing 16,047 / 1,744; Recon 103,726 / 27,676; DDoS 4,779,859 / 1,066,764; DoS 1,389,237 / 318,244
  (1,805,529 / 416,676 with `TCP_IP-DoS-ICMP`).
- The match covers part of each CICIoT2023 family: Spoofing only ARP (no DNS spoofing), Recon without
  HostDiscovery, DoS without HTTP flood. Some shared types are small: Recon-Ping_Sweep has 740 train / 186 test
  rows, ARP_Spoofing 16,047 / 1,744.

**Revisit if:** DATA-9 finds a shared feature computed or scaled differently; CIC publishes a corrected release; or
protocol C is extended to the Bluetooth part of the dataset.

---

## D14 — Where runs happen, what every run records, and where its result goes

**Date:** 2 Dec 2026, revised 10 Dec · **Owner:** Sheghaf (infrastructure) · **Reviewers:** Kareem, Nouran ·
**Status:** accepted: approved on #61 by Nouran (10 Dec) and Kareem (14 Dec), merged 14 Dec. Written 2 Dec, revised on
10 Dec to describe how the runs actually go now, with Kareem's review (2 Dec) and Nouran's (3 Dec).

**Decision.**
- **Reported runs happen on the university workstation** (CSIT compute pool, Slurm, CPU partition), in the team
  image: `docker/Dockerfile` built with rootless Podman and converted to Singularity, run through the `fqml`
  wrapper. Its source is `scripts/workstation/fqml` (#63), installed to `~/bin/fqml`. It runs the clone named by
  `FQML_REPO` (required since #71) at `/workspace`, stages the parquet on each node's local disk, and lets no host
  variable into the image except the MLflow address and the four Slurm ids. The image is the laptops' image:
  `pip freeze` identical and the test suite passing on both (25 Nov).
- **Grids go out as Slurm arrays, one run per task:** `make_e0_tasks.sh` + `e0_grid.sbatch` for E0 (Nouran),
  `make_fed_final_tasks.sh` + `fed_grid.sbatch` for the federated finals (Kareem; `make_fed_tasks.sh` is the
  first-pass grid), all in `scripts/workstation/`. A task asks for **2 CPUs and 6–8 GB** (8 GB in the federated
  grid, 6 GB for E0's normal runs); XGBoost and Random Forest at N = 50,000 per type get more memory and threads when
  submitted (`results/e0_tasks_big.txt`; 16 GB and 28 GB in the E0 grid, with one out-of-memory re-run at 8 / 48 /
  32 GB, `e0_stage_loop.sh`). Each grid runs from its own clone at one commit (E0: `~/FQML-NIDS-grid`; federated
  finals on DATA-6: `~/FQML-NIDS-kareem`), so every run of a grid records the same commit.
- **Laptops (Docker)** are for development, tests and smoke runs (`--smoke` writes to `runs/e0_smoke/`, never
  committed). The Colab notebook and the Drive data copy of the old plan are not used for any run.
- **One table, one machine.** The same run and seed differ by up to 0.06 macro-F1 between a laptop and the
  workstation (3,000-parameter MLP, CONTEXT §5), so every run of one comparison (all models, folds and seeds of a
  protocol) comes from the workstation. A run re-done elsewhere replaces nothing unless the
  whole setting is re-done there.
- **Data.** One cleaned file, `ciciot2023_clean_v1.parquet`, SHA-256 in `data/checksums.json`; on the workstation
  in `~/FQML-NIDS/data/interim/ciciot2023_v1/` (hard-linked into the other clones, since the parquet is not in git)
  and staged by the wrapper on each node's local disk. Every result file records the recorded checksum and the
  file's size (`params.data`).
- **Every run writes one result file** (`fqml/exp/results.py`, format `fqml-e0-result/1`), through a temporary
  file and a rename. A finished run is skipped, so a grid can be re-submitted after an outage without repeating
  work (as on 9 Dec). The folders:

  | Runs | Folder |
  |---|---|
  | E0 on DATA-6 inputs | `results/e0/runs/`, or `$E0_OUTDIR/runs/` when set (e.g. `results/e0_preliminary/`) |
  | E0 on the stand-in inputs (pipeline checks, never reported) | `results/e0_standin/runs/` |
  | Federated finals, FedAvg and centralised arms | `results/fed_final/runs/` |
  | Federated finals, local-only (one score block per client: a different shape) | `results/fed_final/runs_local/` |
  | Federated finals on the stand-in inputs (never reported) | `results/fed_final_standin/` |

  Tuning choices go to `<folder>/tuning/`; model weights to `runs/` (not committed). The results log of a table is
  built from the folders of that table only.
- **What every result file records** (`environment`): the git commit and whether the checkout had changes (next
  rule), the environment hash (SHA-256 of `requirements/lock.txt`), the versions of torch, numpy, pandas,
  scikit-learn, xgboost, pyarrow and pennylane, the machine (node name), platform, Python, device and threads, and
  the Slurm job, array job, array task and node. **The Slurm ids are recorded from 2 Dec on** (the wrapper passes
  them since then, #63); files written before have `environment.slurm = {}` and still name the node under
  `machine`.
- **A result from a changed checkout is not reported.** `environment.git.dirty` is true when a tracked file is
  modified, or when a file that is not committed yet sits under `fqml/`, `experiments/`, `scripts/`, `spikes/` or
  `configs/`; `environment.git.changed` lists those paths (up to 20). The second half is new on 10 Dec (Kareem's
  review): before it, a run of an uncommitted script was recorded as clean. Results, logs and caches are outside
  those folders, so a grid writing its own results stays clean. A dirty run is re-done from a clean checkout before
  it enters a table; the results log carries the flag as `git_dirty`. Files written before 10 Dec were checked only
  for modified tracked files.
- **The results log is built, never edited:** `python -m fqml.exp.results --dirs <folders>` writes
  `results/results_log.csv` from the result files; tables and charts come from it by script
  (`scripts/make_e0_tables.py`, EVAL-4).
- **MLflow** stays available for looking at laptop runs (port 5001) but is not the record: nothing is reported from
  MLflow alone. INTERFACES §5 still lists MLflow parameters; the same fields are in the result file. Saying "the
  result file is the record" in INTERFACES would be an "Interface change" PR.

**Why.** One image everywhere and the measured speeds make the workstation the place for grids: one run is no
faster there than on a laptop (159 s against 141 s), but 15 runs finished in 621 s as one array against about 40
minutes one after another on a laptop (CONTEXT §3). The result file carries what is needed to repeat a run:
commit, lock-file hash, data checksum, run ID, settings, machine and Slurm job.

**Revisit if:** runs that need the workstation would end after the account does (extended by the supervisor past
8 Dec; it now ends Tue 23 Mar 2027); the team adopts a CUDA image; a table needs a field the result file does not
have.

---

## Gate 1 — sign-off

**Date:** Fri 1 Jan 2027 · **Status:** signed by Sheghaf. Nouran, Ganna and Kareem add their lines to the table below.

**What is signed off.** The E0 report (`docs/reports/E0_report.md`, #73, final for the sign-off on 31 Dec) and the
final E0 tables and `results_log.csv` (705 runs, #127). The report's 31 Dec row counts, because #132 is merged with all
four approvals.

**A check that failed, accepted as reported: PRIV-3 check 1.** Our DP-SGD against Opacus, 8-class macro-F1 within
0.05 on one pre-specified seed. It passed at ε = 1 and failed at ε = 8 by 0.002 (gap 0.052, job 701). The verdict stays
False, as D13 says ("PRIV-3 check 1 is not re-scored"). The 25-seed follow-up (mean gap +0.003, 95% CI [−0.014, +0.020],
`experiments/priv3_followup/`) is reported beside it, not in its place. The privacy accounting matches (ε 7.995 against
7.999). Signing off accepts this miss: our DP-SGD stays the one used for every PRIV-4 model, and the E0 report and the
privacy chapter report check 1 as failed.

**What starts once all four have signed** (`docs/SCOPE.md`, rule 3 of the work run before the sign-off): the privacy
runs on folds 1–4 (PRIV-4 Amendment 1), FED-8, membership inference Stage 1 and the hardware run (E6), Kareem's IBM
timing test included. The internal Phase 2 results on draft pull requests may then be merged.

| Member | Signed | With |
|---|---|---|
| Sheghaf | Fri 1 Jan 2027 | the PRIV-3 check 1 miss above |
| Nouran | | |
| Ganna | | |
| Kareem | | |

---

## Pending decisions

**All six written decisions are accepted** (by all four in the approvals PR, Dec 2026): the D9 addition
(`Number`), D11 part 2, D13 (with Kareem's two changes), E5, D12 and D16. The same PR records the approval by all
four of the protocol B sensitivity check proposed in `docs/PREREG_E0.md` §7 (row of 3 Dec 2026).

D14 (where runs happen, result files, environment tags) was approved by its reviewers on #61 and merged on 14 Dec.

**Not written yet:**

| # | Decision | Owner | Due |
|---|---|---|---|
| D10 | CICIDS2017 labels and split | Ganna | Fri 18 Dec |
