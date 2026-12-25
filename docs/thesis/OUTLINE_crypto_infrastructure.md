# Thesis chapter outline — A post-quantum channel and the infrastructure for leakage-free experiments (WRITE)

**Author:** Sheghaf · **Status:** outline, Phase 1 (2 Dec 2026, revised 10 Dec with Kareem's and Nouran's reviews
of #61) · Each section names the repository file or task its
content comes from, and whether that result exists yet. The chapter has two halves: the channel that protects the
federated messages (E7), and the machinery that makes every result in the thesis repeatable and free of leakage.

## Part I — The post-quantum channel

### 1. What the federated messages need protecting from
- The attacker on the link: reads, drops, replays, alters or records the model messages to decrypt later
  (`docs/THREAT_MODEL.md`, row "Outsider on the link"). Model updates carry information about a site's traffic,
  so confidentiality matters, not only integrity.
- Harvest now, decrypt later: why a link protected today with classical key exchange alone is a risk for data that
  must stay private for years.
- What the channel does not cover: a real site with a valid key sending a poisoned update (Kareem's chapter,
  robust aggregation), and message sizes and timing (`docs/PQ_CHANNEL.md` §5).
- And robust aggregation does not close that gap on non-IID sites either: on the sites split, coordinate-wise median
  and trimmed mean do not protect the attacked family (Web recall 0.07 with FedAvg, 0.10 with median and 0.08 with
  trimmed mean, stand-in grid, `docs/thesis/CHAPTER_attacks_defences_draft.md` §4), because a site that alone holds
  an attack type looks like an outlier to the rule, so what only it knows is discarded. The channel proves who sent an update, not that the update is honest.

### 2. Background: the NIST post-quantum standards
- ML-KEM (FIPS 203, key encapsulation) and ML-DSA (FIPS 204, signatures): what each does, key and signature sizes.
- Hybrid key exchange (post-quantum + X25519): protection holds unless both are broken; why it is the common
  transition choice. CNSA 2.0 as the all-post-quantum option (`cnsa2`).

### 3. The channel's design (D15, `fqml/pq`, INTERFACES §4)
- Handshake in 3 messages: fresh ML-KEM and X25519 keys per connection (forward secrecy), transcript signed with
  pinned ML-DSA-65 identity keys, session keys from HKDF over both secrets, key confirmation both ways.
- Messages: AES-256-GCM, one key per direction, sequence number in the authenticated data.
- Signed model envelopes (weights, round, purpose, signer): a stored model can be checked later; an old round
  cannot be replayed.
- Settings files and the settings fingerprint: why a site cannot be talked down to a weaker mode.
- Pinned keys instead of certificates (like SSH `known_hosts`): simpler for a small fixed federation; the cost is
  manual key distribution.
- Design choices that remove whole classes of bugs: received bytes are never unpickled (`serialize.py`); every
  failed check raises and closes the link.

### 4. Verification (exists)
- `tests/test_pq_channel.py`, 42 tests: tampering, replay, reordering, impostor keys, every downgrade pair, a man
  in the middle editing the handshake, stale models, malformed input.
- Interoperability with OpenSSL's independent FIPS 203/204 implementation.
- Mutation check: 12 deliberate bugs, each caught by the suite (D15).
- Limit: the protocol is not formally verified; a symbolic model (e.g. Tamarin or ProVerif) is future work.

### 5. Cost on real federated messages (E7; first runs 24 Dec on synthetic rows)
- Plan: `docs/PQ_BENCHMARK_PLAN.md`. Settings `none`, `classical`, `default`, `cnsa2`; model sizes from 59 to
  ~77,000 parameters and a 1,000,000-parameter reference; 3 and 10 sites; LAN, WAN and a constrained link
  (`tc netem`); a small device if funded.
- Results: handshake time and bytes, bytes per round beyond the weights, CPU and memory, round time; the final
  weights equal the unprotected run. First tables: `results/e7/E7_tables.md`.
- Finding to lead with: the overhead depends on the model's size. Signatures make the messages of a 59- or 64-parameter
  model 15–17 times its weights and leave a 70,000-parameter model's unchanged (1.01). It is an effect of small models,
  quantum or not. *(Times and CICIoT2023 rows: workstation or laptop runs, to do.)*

### 6. Attacks on the live link (first run 24 Dec)
- An attacker node in the lab: handshake editing relay, replay, downgrade, impostor keys; each rejected with its
  reason. Fourteen attacks against four settings: `results/e7/attacks.md`. In the lab network with an attacker node: to
  do.

## Part II — Infrastructure for repeatable, leakage-free results

### 7. One environment everywhere (D5, D14)
- Frozen lock file and one Docker image; the same image on laptops and on the university workstation
  (Podman → Singularity); `pip freeze` identical, the test suite passing on both (25 Nov).
- Where runs happen and what every run records: commit and whether the checkout had changes (including files not
  committed yet, from 10 Dec), lock-file hash, data checksum, machine, Slurm ids (D14). The Slurm ids are recorded
  from 2 Dec on; files written before have `environment.slurm = {}` and name only the node.
- Measured: one run is not faster on the workstation, many runs in parallel are (15 runs in 621 s against
  ~40 min); laptop and workstation can differ by up to 0.06 macro-F1 on the same run and seed, hence one machine
  type per table (D14).

### 8. One command per run (EXP-0, EVAL-3)
- `python -m fqml.exp.e0`: training sample, tuning only on seed 0 of protocol A, thresholds from validation, the
  test block scored once, one result file; finished runs skipped. Why each rule prevents a known way of fooling
  oneself (tuning on test data, picking the best seed, thresholds set on the test block).
- Stand-in inputs can never be reported by mistake (separate folder).

### 9. Measuring without leakage (EVAL-1, H-10)
- Metrics module: thresholds at fixed false-positive rates set on validation; 8-class and 7-class from the same
  predictions; per attack type; unseen types; scores on test rows with no exact twin in training and on rows with
  no label conflict (PREREG_E0 §2).
- Training loop: best weights restored, deterministic batch order, the global random state untouched; why
  determinism matters for paired comparisons.

### 10. Deciding with five folds (EVAL-2)
- The fold as the unit; the corrected paired t-test (Nadeau and Bengio) and Holm's correction.
- A finding from building it: with the training sample in the correction term (r ≈ 62) no comparison could ever be
  decided; with the training block (r ≈ 1/3) it can (PREREG_E0 §7, 1 Dec). How the error was caught before any
  result existed.
- Classical-equivalent size, and why actual parameter counts matter (`mlp_p120` and `mlp_p128` are one network).

### 11. Tables by script (EVAL-4)
- `scripts/make_e0_tables.py`: every table and chart from `results/results_log.csv`, nothing edited by hand.

### 12. Limits
- Simulation of the federation for the experiments; the channel measured on a lab network, not on industrial
  hardware (unless the devices are funded); key files are plain files on disk; no secure aggregation (SCOPE).
