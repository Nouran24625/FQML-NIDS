# FQML-NIDS — Frozen interfaces

**Version:** 2.8.0 (see change log) · **First frozen:** 2 Nov 2026 (Gate 0) · **Amended:** 24 Dec 2026
(per-fold preprocessing, DATA-6, section 1.3; finite-shot mode of `TorchVQC`, Q-1; federated section 3, FED-1 / FED-3 / FED-6 / FED-7; earlier amendments in the change log and `docs/DECISIONS.md`)

Every track codes against what is written here. **Any change to an item in this file needs a pull request
that (1) says "Interface change" in its title, (2) updates this file and its change log, and (3) is approved
by the owner of that section plus one other member.**

| Section | Owner |
|---|---|
| 1. Data files, folds and preprocessing | Ganna |
| 2. Models (quantum and classical) | Nouran |
| 3. Federated loop and partitions | Kareem |
| 4. Privacy and post-quantum hooks | Nouran (privacy), Sheghaf (post-quantum channel) |
| 5. Results logging | Sheghaf |

Items marked **(Phase 1: TASK)** are agreed signatures whose code is written in that Phase 1 task. Everything
else is implemented and tested on `main`.

---

## 1. Data files, folds and preprocessing (owner: Ganna)

### 1.1 Cleaned dataset file (cleaner v1)
- Path: `data/interim/<dataset>_v1/<dataset>_clean_v1.parquet` (CICIoT2023:
  `data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet`), written by `fqml.data.clean_ciciot2023_v1`;
  CICIoMT2024: `data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet`, written by
  `fqml.data.clean_ciciomt2024_v1` (DATA-8b; differences below).
  One row group per source file. Never committed; its SHA-256 is recorded with
  `python -m fqml.data.checksums record interim/<dataset>_v1`.
- Cleaning report (committed): `results/data_reports/<dataset>_clean_v1.json`: counts after every step,
  duplicate and conflict rates, the settings used, and the `row_id` range of every attack type and file.
- **Row order is part of the interface:** native labels in label-map order, then files by number, then rows
  as they are in the file. Nothing is shuffled. Every attack type's rows are one contiguous `row_id` range.
- Columns:

| Column | Type | Meaning |
|---|---|---|
| `row_id` | int64 | Position of the row in the cleaned file, 0 … N−1. Fold manifests name rows by it |
| `file` | str | Source capture file name (e.g. `DDoS-ICMP_Flood3.pcap.csv`). **Never a feature** |
| `file_seq` | int32 | The file's number inside its attack type (no number = 0) |
| `row_index` | int64 | 0-based row of the source CSV (before any row was removed) |
| `native_label` | str | The dataset's own label (CICIoT2023: 34 labels) |
| `family` | str | Attack family from `fqml/data/label_maps/<dataset>.yaml` (primary map) |
| `y` | int64 | Family index; **0 is always Benign** |
| `dup_group` | int64 | Rows with identical feature values share one id (over all files and labels). Duplicates are **marked, not deleted** |
| `conflict` | int8 | 0 = all rows with these feature values have one native label; 1 = several attack types of one family; 2 = several families |
| `sample_rate` | float32 | Share of this attack type's rows that were kept (1.0 = all). Metrics weight a row by `1 / sample_rate` |
| `ts` | float64 | Only if every source CSV has it: the capture timestamp, an order key. **Never a feature** |
| feature columns | float32 | The dataset's standard features present in every source file (`fqml.data.schema.CICIOT2023_FEATURES`) |

- Rows with NaN or ±inf are removed (counted per file). Nothing else is removed unless decision D8 chooses
  `--conflicts drop-cross-family`. The sampling cap (`--per-label-cap`) is also decision D8.
- Families (CICIoT2023, in index order): Benign, DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai.
  For the VQC, family index = readout output index. Binary task: `y_binary = (y != 0)`.
- **Label-map variants.** The 8 families are the primary task. `load_label_map(name, variant)` and
  `family_index(native_label, name, variant)` give a variant's classes from `native_label`; the file itself
  always stores the primary `family` and `y`. Variant `c7m` (CICIoT2023): DDoS and DoS merged, 7 classes
  (Benign, DDoS_DoS, Recon, Web, BruteForce, Spoofing, Mirai). Whether it is reported is decision D17.
- **CICIoMT2024 (DATA-8b, `docs/specs/DATA-8b.md`).** Same columns in the same order, plus `is_attack` (int8: 0
  for Benign, 1 for every attack row) and `cic_split` (str: `train` or `test`, the CIC folder), after
  `sample_rate` and before the features. The features are the 37 of the CICIoT2023 v1 file, same names and
  order. Row order: types in label-map order, inside a type the CIC test files first, then the CIC train files,
  each by part number. Families keep the CICIoT2023 indices (D16; label map `ciciomt2024.yaml`); the 5 MQTT
  types are outside the eight: `family` = `MQTT`, **`y` = −1**. `sample_rate` = 1.0 (no cap). `evaluate()`
  leaves rows with `y` < 0 out of the 8- and 7-class scores and counts them as attacks in the binary score.
- The Phase 0 file `data/interim/ciciot2023_pcapcsv_clean.parquet` (v0) is **retired**: it may not be used
  for any result (see `docs/DECISIONS.md`, Phase 0 amendments).

### 1.2 Evaluation protocols and fold manifests
- Three protocols (decision D8a sets their details):
  - **A, time-blocked (primary):** each attack type's rows, in recorded order, cut into 5 blocks; fold k
    tests on block k, validates on block k+1 (wrapping), trains on the rest, with a gap of dropped rows at
    every boundary between blocks of different roles. The benign capture is handled the same way.
  - **B, unseen attack type:** whole attack types held out inside a family.
  - **C, independent dataset:** train on CICIoT2023, test on CICIoMT2024 (shared classes; needs D16). Manifest
    `data/folds/ciciomt2024_C.json`: **one fold**, test = every CICIoMT2024 row, train and validation empty,
    `"train_from": "data/folds/ciciot2023_A.json"`. The E0 runner scores each protocol A fold k's saved model on
    it, with fold k's CICIoT2023 DATA-6 settings (no refit) and the thresholds of the protocol A run (fold k's
    CICIoT2023 validation block). PREREG_E0 scores count the five shared families; MQTT is binary only.
  - `R`, the old random row split, exists only to measure leakage (Checkpoint 1). Never a reported result.
  - `S`, a one-fold site split of CICIoMT2024 (FED-8; DATA-8b §7.2). Manifest `data/folds/ciciomt2024_S.json`:
    inside every attack type, test = the CIC test rows, validation = the last 25% of the CIC train rows, train = the
    CIC train rows before them; both gaps (protocol A's rule) are cut from train only. Only the two-lab runner
    (`experiments/fed8_two_labs.py`) trains on it, with fold 0's CICIoT2023 settings file
    (`results/preprocess/ciciot2023_A_f0.json`, no refit) and fold 0's CICIoT2023 learning rate for both labs; the E0
    runner does not take `S`. Attack types with `y` < 0 (MQTT) are neither trained nor scored.
- **Fold manifest:** `data/folds/<dataset>_<protocol>.json` (committed), format `fqml-folds/1`
  (`fqml/data/folds.py`). For every fold it lists the train, validation and test rows as `row_id` ranges
  `[start, stop)`; it also records the gap used for every attack type and the cleaning report it was built
  from. `load_manifest(path)`, `fold_rows(manifest, fold, role)` → sorted `row_id` array.
- **Every manifest must pass `check_manifest`:** no row has two roles in a fold; rows of different roles
  inside an attack type are at least the gap apart; no row is a test row in two folds; for protocol A every
  row is a test row exactly once; for protocol C there is one fold, `train_from` is set, train and validation
  are empty and the test set is every row; for protocol S there is one fold and every attack type's range is exactly
  [test][gap][train][gap][validation].
- Protocol A is built with `python -m fqml.data.folds build-a --report <cleaning report> --gap <rows>`.
  Protocol B: `build-b` (DATA-3). Protocol C: `python -m fqml.data.folds build-c --report <cleaning report>
  --dataset ciciomt2024 --train-from data/folds/ciciot2023_A.json` (DATA-8b). Protocol S: `build-s --report <cleaning
  report> --dataset ciciomt2024 --gap 100` (FED-8).
- Order is fixed: **split first, then balance or sub-sample the training side only.** Test blocks keep the
  class mix of the cleaned file.
- **Twins.** A test row whose `dup_group` also occurs in that fold's training rows is a twin
  (`fqml.data.folds.twin_mask`). Scores are reported on all test rows and again without twins.

### 1.3 Preprocessing (fitted per fold, on that fold's training rows only)
Spec: `docs/specs/DATA-6_preprocessing.md`. Code: `fqml/data/preprocess.py`.
- **Fitting sample:** at most 20,000 of the fold's **training** rows per native attack type, spread evenly over
  time (`cap_per_label`, no randomness); labels for selection = the 8-class family `y`. The same fitted settings
  serve every model of the fold, whatever its own training-sample size. Validation and test rows are only transformed.
- **Features:** the cleaner's `report["features"]` minus `exclude` (default `("IAT", "Number")`, D9 and its
  addition) → 35 for CICIoT2023. `row_id`, `file`, `file_seq`, `row_index`, `dup_group`, `conflict`,
  `sample_rate`, `ts`, `y` are never model inputs.
- **Steps, in order:** (1) `log1p` if training min ≥ 0 and p99 > 100 × median (median 0: heavy if p99 > 0 and the
  feature is not a 0/1 flag); (2) clip to the 1st/99th training percentiles `[lo, hi]`; (3) `hi == lo` → constant:
  maps to 0, never chosen; (4) mutual information with `y` from 32 equal-count bins, in nats; (5) top 8 in
  decreasing MI, skipping a feature with |Spearman ρ| ≥ 0.95 (on the clipped fitting sample) with an already
  chosen one; (6) `x' = π · (clip(x) − lo) / (hi − lo)`.
- **Model inputs are float32 in [0, π]**, for every model (quantum and classical), from the same fitted settings.
  Feature sets: `all` (35, order of `report["features"]`) and `top8` (rank order).
- **API:** `fit(train_df, y_train, *, features, exclude=("IAT", "Number"), top_k=8, log_ratio=100.0, n_bins=32,
  max_abs_rho=0.95)` → `Preprocessor`; `pre.transform(df, feature_set="top8"|"all")` → float32 `[n, k]` (columns
  read by name); `pre.to_json(path)`, `Preprocessor.from_json(path)`. `Preprocessor` holds per feature `log`, `lo`,
  `hi`, `constant`, `mi`; plus `top8`, `skipped` (feature, the chosen feature it duplicated with the highest |ρ|,
  ρ), `exclude`, `fit_rows` (fitting-sample size per family), `dataset`, `protocol`, `fold`, `commit`.
- **Settings files (committed):** `results/preprocess/<dataset>_<protocol>_f<fold>.json`, format
  `fqml-preprocess/1`, written by `python -m fqml.data.preprocess --dataset <d> --protocol <A|B> [--fold k]`.
  The E0 runner reads them and refuses a fold without a file; the federated scripts read them when present.

---

## 2. Models (owner: Nouran)

### 2.1 Common contract
Every model is a `torch.nn.Module` with `forward(x) -> logits`:
- `x`: float tensor `[batch, n_features]`, values in [0, π].
- `logits`: `[batch, n_classes]`. **Binary models also return 2 logits**, so one cross-entropy path works
  for every model and task.
- The parameter count is `sum(p.numel() for p in model.parameters() if p.requires_grad)`
  (`fqml.models.vqc.n_params`). **Results log this actual count**, never a target size.
- `forward` must be `torch.func.vmap`-safe (no Python branching on tensor values, no in-place ops on
  inputs), because the federated loop trains clients in one batched call (section 3).

### 2.2 VQC: circuit v2 (decisions D6 + D7)
- Classes: `fqml.models.vqc.VQC` (PennyLane, the reference), `fqml.quantum.torch_sim.TorchVQC` (training,
  D1) and `fqml.quantum.qiskit_circuit.build_vqc` (hardware, E6). **All three build the same circuit;**
  tests check PennyLane = TorchVQC and Qiskit = TorchVQC on every CI run.
- Constructor (same for `VQC` and `TorchVQC`):
  `(n_qubits=8, n_classes=2, n_layers=3, seed=0, entangler="chain", version=2, readout="local")`.
- Each layer: `RY(x_q)` on every qubit, then `RZ(θ[l,q,1])`, `RY(θ[l,q,0])`, then CNOT chain
  `q → q+1` (no wrap-around). Layout lives in `fqml/quantum/layout.py`.
- `n_out = 1` for binary (output `[0, logit]`), else `n_classes`. Requires `n_out ≤ n_qubits`.
- **Readout** (`readout`):
  - `"local"` (default, D6): output k reads ONE qubit, the k-th of the **last** `n_out` qubits;
    `logits = scale · z + bias`, `scale [n_out]`.
  - `"linear"`: every output is a trained weighted sum over **all** n qubits;
    `logits = z · scaleᵀ + bias`, `scale [n_out, n]`. It starts as the local circuit (weight 2.0 on the
    qubit the local readout would read, 0 elsewhere), so with the same seed both begin as the same model.
- Weights: `theta [L, n, 2]` (index 0 = RY angle, 1 = RZ angle), `scale` as above, `bias [n_out]`;
  same values for the same seed in every implementation.
- Parameter counts (n = 8, L = 3). **Every parameter can affect the output** (0 dead parameters, D6):

| | binary | 8 classes | 7 classes (`c7m`) |
|---|---|---|---|
| local readout | 50 | 64 | 62 |
| linear readout | 57 | 120 | 111 |

- `entangler` values: `"chain"` (default), `"ring"`, `"none"`.
  - `version=1` and `entangler="ring"` stay available **only** to reproduce results from before 20 Oct.
  - **`entangler="none"`** removes every CNOT: the entanglement-free control. Each qubit then evolves
    alone, so `<Z_q>` depends only on feature q. **With the local readout this control is invalid:** each
    output sees one feature (binary: 42 of the 48 angles never reach the output). The control is therefore
    always `entangler="none", readout="linear"` (model name `vqc_noent`), and it is compared with
    `entangler="chain", readout="linear"` (model name `vqc_lin`): the two differ only by the CNOT gates.
- Per-sample weights: `TorchVQC.logits(x, theta, scale, bias)` accepts `theta [B, L, n, 2]`, `bias [B, n_out]`,
  and `scale [B, n_out]` (local) or `[B, n_out, n]` (linear). This is what DP-SGD per-sample gradients use (D4).
- **Finite shots** (`TorchVQC` only, Q-1, `fqml/quantum/shots.py`): extra constructor arguments
  `shots=None, shot_grad="shift"`; `TorchVQC.logits(..., shots=...)` and `TorchVQC.expz(x, theta, shots=...)`
  override the model setting for one call. `shots=None` (default) is the exact simulation with backprop,
  unchanged. `shots=S`: every sample's circuit is measured S times (one bitstring per shot for all qubits)
  and `<Z>` is the average. Gradients for `theta`: `shot_grad="shift"` uses the parameter-shift rule with
  S shots for each of the 2 × 48 shifted circuits (what hardware training does); `shot_grad="exact"` keeps
  the exact gradient (noise in the outputs only). `scale` and `bias` get autograd gradients from the
  sampled `<Z>`; inputs `x` get no gradient. Per-sample weights work with shots. Optional attributes:
  `shot_generator` (a `torch.Generator` on the model's device) and `shot_max_rows` (memory cap).
  `TorchVQC.probs(x, theta)` returns the `[B, 2^n]` bitstring probabilities.

### 2.3 Classical models and the model size setting
- `fqml.models.mlp.MatchedMLP(n_in, n_classes, target_params, seed=None)`: one hidden layer (ReLU) whose
  width gives the parameter count closest to `target_params`. `target_params` is **the model size setting**.
- **MLP size ladder** (`fqml.models.sizes.size_ladder(n_in, n_classes, vqc_params)`): the VQC's own count
  (50 / 64), then 128, 256, 512, 1,000 and 3,000 parameters. Same model family at every rung; only the width
  changes. With 8 inputs the sizes reached are 46, 123, 255, 508, 1,003, 3,005 (binary) and 59, 127, 263,
  518, 994, 3,000 (8 classes).
- Model names in run IDs: `vqc` (chain, local readout: the main model), `vqc_lin` (chain, linear readout),
  `vqc_noent` (no CNOTs, linear readout: the entanglement-free control), `mlp_p<target>` (e.g. `mlp_p50`,
  `mlp_p128`), `rff`, `lr`, `xgb`, `rf`, `mlp_large`.
- **(Phase 1: CLS-1, Q-3)** logistic regression, MLP-large (2 × 256), XGBoost, random forest and the
  random-Fourier-feature model. PyTorch models follow 2.1; scikit-learn / XGBoost models use the same
  data, folds and seeds.

### 2.4 Centralised training
`fqml/train/loop.py`: `train(model, X, y, n_classes, epochs, batch_size, lr, seed)` with class-weighted
cross-entropy (weights ∝ 1/√frequency, mean 1) and Adam. The same loop trains every PyTorch model.
Validation data and early stopping: **(Phase 1: H-10)**.

---

## 3. Federated loop and partitions (owner: Kareem)

### 3.1 Partitions (`fqml/fl/partition.py`)
- Every partitioner returns `list[np.ndarray]`: client k → sorted row positions into the **training rows of
  one fold**. Fully determined by its seed.
- `iid_partition(n_rows, n_clients, seed)` and `dirichlet_partition(y, n_clients, alpha, seed, min_size=10)`.
- `type_partition(native_label, seed, *, benign="BenignTraffic")` (FED-3): one attack type per client (sorted
  by name; the most extreme skew), benign rows spread evenly over all clients.
- `sites_partition(native_label, n_sites, types_per_site, seed, *, benign="BenignTraffic", groups=None)`
  (FED-3): the **sites split**. Each client is a site that holds an equal share of the benign rows plus exactly
  `types_per_site` attack types; every attack type is held by at least one site; a type's rows are split evenly
  among the sites holding it. Returns `(partition, site_types)`, `site_types[k]` = sorted attack types of site k.
  With `groups` ({attack type: group}, e.g. its family) sites hold whole groups and `types_per_site` counts groups.
- Every partitioner gives each row to exactly one client (label attacks rely on this, `docs/ATTACKS.md`).
- Charts and per-client counts for one fold: `python -m experiments.fed3_partitions --fold 0`
  (`results/partitions/fed3_<protocol>_f<fold>.json`, figures beside it).
- Saved with `save_partition(parts, path)` as `.npz` with keys `client_000`, `client_001`, …; loaded with
  `load_partition(path)`. Path: `data/partitions/<dataset>_<protocol>_f<fold>_<scheme>_n<N>_s<seed>.npz`,
  for example `data/partitions/ciciot2023_A_f0_dir0.5_n50_s0.npz`. Not committed (derived from data).

### 3.2 Batched FedAvg (`fqml/fl/batched.py`, decision D3)
```python
run_fedavg(model, X, y, parts, *, rounds, clients_per_round, local_steps=50, batch_size=64,
           lr=0.01, class_weights=None, seed=0, device="cpu", mode="batched",
           X_val=None, y_val=None, on_round=None, dtype=torch.float32, families=None,
           aggregator=None, attack=None, malicious=None) -> FedResult
```
- Each round: sample `clients_per_round` clients without replacement → each trains `local_steps`
  mini-batches of `batch_size` from its own rows, with a **fresh Adam every round** → FedAvg weighted by
  client row counts.
- `mode="sequential"` is the one-client-at-a-time reference. `tests/test_batched_fedavg.py` (random data)
  and `tests/test_fedavg_real_data.py` (traffic-like data in CI; real CICIoT2023 rows when the cleaned file
  is on the machine) check both give the same global weights. `fqml.fl.equivalence.compare_modes` is the
  same check as a function; **the federated trial run calls it on its real data before round 1**
  (Phase 1: FED-4).
- `mode="local"` (FED-7): **local-only training.** Every client trains alone on its own rows, `local_steps`
  steps in every round (rounds × local_steps in total, as many as the global model gets), one Adam per client for
  the whole run, no aggregation. `clients_per_round` is ignored. `FedResult.params` is `None`;
  `FedResult.client_params` holds one model per client (`dict[name, tensor[N, …]]`). Reported with each client's
  recall on attack types it never held: `fqml.fl.unseen` (`held_types`, `unseen_scores`, `per_client_unseen`).
- `FedResult.params`: final global weights (`dict[name, tensor]`). `FedResult.history`: one dict per round
  with `round`, `clients`, `train_seconds`, `seconds`, and `val_macro_f1`, `val_accuracy` when validation
  data is passed. `FedResult.final_val`: with `X_val` and `families=` (FED-1), the full validation scores at
  the end (one dict per client in `mode="local"`).
- Defaults (Plan §8.1): N = 50 clients, 20 per round, 100 rounds, 50 local steps of 64, Dirichlet α = 0.5.
- **Where robust aggregators and attacks plug in (Phase 1–3):** they act on the stacked client weights
  (`dict[name, tensor[K, …]]`, flattened to a `[K, P]` matrix when needed) between local training and
  aggregation. An aggregator is a function `stacked, n_rows -> global params`, with the same signature as
  `fedavg`. An attack modifies the rows of malicious clients before aggregation. Every robust aggregator is
  measured with zero attackers first.
- **(FED-6)** `aggregator=` takes such a function (default `fedavg`); `fqml.fl.robust` gives
  `coordinate_median`, `trimmed_mean(..., beta=0.2)` and `get_aggregator("fedavg" | "median" | "trimmed_mean")`.
  Both robust ones work coordinate by coordinate and ignore `n_rows`. `attack(stacked, chosen, malicious) ->
  stacked` runs before aggregation; `chosen` = the round's client ids `[K]`, `malicious` = `[K]` bool. The run's
  `malicious=` is the `[n_clients]` bool mask (`fqml.attacks.poison.choose_malicious`); with it, each history entry
  gains `malicious` (malicious clients in that round). Neither hook applies to `mode="local"` (refused).
  Zero-attacker control: `python -m experiments.fed6_zero_attacker --fold 0 --rounds 100`.
- `evaluate(model, params, X, y, batch_size=8192, *, families=None)` returns `macro_f1` and `accuracy` as
  before; with `families` (FED-1) it adds `multiclass` and `binary` from the shared metrics module
  (`fqml.eval.metrics`, EVAL-1: per-class precision / recall / F1, confusion matrix, ROC-AUC, PR-AUC, F1 and
  false-positive rate at the default decision). Fixed-FPR thresholds are set on validation by the runner.
  `predict_proba(model, params, X)` gives the probabilities the runner passes to `fqml.eval.metrics.evaluate`.
- **Attacks** (FED-2, `fqml/attacks/poison.py`, `docs/ATTACKS.md`): label flipping and class suppression are
  label attacks; `poison_labels(y, parts, attack, ...)` returns the training labels passed to `run_fedavg` in
  place of `y`.

---

## 4. Privacy and post-quantum hooks (owners: Nouran privacy, Sheghaf post-quantum)
- DP-SGD on the VQC uses per-sample weights (D4): each sample gets its own weight copy via
  `TorchVQC.logits(x, theta[B, …], …)`, one backward pass gives all per-sample gradients, then
  clip → sum per client → add noise. It runs inside the client's local step of the batched loop.
- Privacy accounting reports (ε, δ) per run; Nouran sets δ before the first DP run (decision D13, which
  also states the privacy unit: one flow record in centralised runs; a device or a site in federated runs).
- Post-quantum channel (`fqml/pq`, D15): ML-KEM-768 key exchange and ML-DSA-65 model signing (liboqs 0.16.0),
  hybrid with X25519 by default. Used in E7. `python -m fqml.pq.smoke` must pass on every machine.
  Guide: `docs/PQ_CHANNEL.md`.
  - **Settings:** `configs/pq/<name>.yaml`, loaded with `fqml.pq.config.load_config(name)`: `default` (above),
    `cnsa2` (ML-KEM-1024 + ML-DSA-87, SHA-384), and the E7 baselines `classical` (X25519 + Ed25519) and `none`.
    Server and sites must load the same file; the handshake refuses different settings.
  - **Keys:** `python -m fqml.pq.keys gen server site-01 ... --config <name>` writes `keys/<name>/<party>.key`
    (secret; `keys/` and `*.key` are git-ignored) and `<party>.pub` (pinned by the other side).
    Each settings file has its own key folder (an ML-DSA-65 key cannot sign for `cnsa2`).
  - **API for E7:** server `Listener(cfg, me, trust, host, port).accept() -> Link`; site
    `connect(cfg, me, server_pub, host, port) -> Link`; `load_server(cfg, dir)` / `load_site(cfg, dir, name)`
    read the key folder. `Link.send_model(weights, round=r, purpose="global" | "update" | "final", meta={...})`
    and `Link.recv_model(round=r, purpose=...) -> ModelMessage(weights, round, purpose, signer, meta)`.
    `weights` is a dict of named tensors or arrays (like `FedResult.params`) or a list of arrays (Flower);
    numpy arrays come back (`fqml.pq.serialize.to_torch` converts). `Link.stats`: handshake time and bytes
    on the wire, for E7.
    `Listener.accept_sites(n, timeout=120) -> {site: Link}` waits for `n` different sites with the handshakes side by
    side, so a client that connects and stays silent holds up nobody (up to 31 of them: at 32 unfinished handshakes
    new connections are dropped); refused connections are listed in `Listener.refused`. A handshake must finish within
    `Listener(handshake_timeout=10)` seconds in total, and no handshake frame may be over 64 KB; both limits hold for
    `accept()` too. A server for more than one site uses `accept_sites`.
  - **E7 runs** (`experiments/e7_pq_federated.py`) sign the run's token into every model's `meta["run"]` and refuse a
    model signed for another run; the envelope itself carries only the round, the purpose and the signer.
  - **Errors:** every failed check raises a `fqml.pq.primitives.SecurityError` (`HandshakeError`,
    `IntegrityError`, `SignatureError`) and closes the link. Never catch one to carry on with the data.

---

## 5. Results logging (owner: Sheghaf)
- **Run ID:** `E{n}-{dataset}-{model}-{variant}-{protocol}-f{fold}-s{seed}`, for example
  `E0-ciciot2023-vqc-c8.top8-A-f0-s0`. Built and parsed only with `fqml.utils.run_id`
  (`make_run_id`, `parse_run_id`, `setting_runs`). No part contains `-`.
  - `variant`: the rest of the setting, joined with dots: task (`c2` binary, `c8` eight families, `c7m`
    DDoS and DoS merged), features (`top8`, `all`), federated split (`iid`, `dir0.5`, `sites`), privacy
    (`eps8`), …
  - Two-lab runs (FED-8) add `twolabs.<arm>`: `E0-ciciomt2024-vqc-c8.top8.twolabs.fedavg-S-f0-s0`. The dataset and
    protocol parts are the lab whose test block is scored, and the arms are named from its side: `fedavg`, `central`
    and `central_reset` were trained on both labs, `local` on the scored lab only, `other` on the other lab only.
    The result file and the results log name the training data in `trained_on`, and say in `preliminary` why a run is
    not to be reported yet (empty: no such mark). `no_twin` leaves out test rows with a twin in the training block of
    any lab the model was trained on.
  - `protocol`: `A`, `B`, `C`, `R` (old random split, leakage reference only) or `S` (FED-8 site split).
  - `fold`: 0–4 for A; the index of the held-out group for B; **for C, the protocol A fold (0–4) of the scored
    model** (DATA-8b Q3; protocol C: 5 × 3 = 15 runs per setting); 0 for R and S.
  - The `dataset` part is the dataset the run is tested on: `E0-ciciomt2024-vqc-c8.top8-C-f0-s0` scores
    `E0-ciciot2023-vqc-c8.top8-A-f0-s0`'s model.
- **Folds and seeds: every reported setting runs on all of its folds × seeds 0, 1, 2** (protocol A:
  5 × 3 = 15 runs). The fold is the unit of comparison: seeds are averaged inside a fold first, and models
  are compared pairwise across folds. Fold 0, seed 0 runs first; the rest only after it looks right.
- **MLflow:** tracking URI `sqlite:////workspace/mlruns/mlflow.db`; one experiment per experiment number
  (`E0`, `E1`, …); spikes in `phase0-spikes`. UI on host port 5001.
- **Params logged for every run:** run ID, dataset, cleaned-file fingerprint, protocol, fold, features,
  task and label-map variant, model, `target_params` and the actual parameter count, entangler, circuit
  version, n_clients, clients_per_round, partition scheme and α, rounds, local_steps, batch_size, lr, seed,
  device, git commit hash.
- **Metrics:** per round `val_macro_f1`, `val_accuracy`, `round_seconds`; at the end test macro-F1,
  accuracy, per-class F1, recall, false-positive rate (benign flagged as attack), PR-AUC, total seconds;
  the same scores on test rows with no twin in training (1.2). Rows are weighted by `1 / sample_rate`.
- **Artifacts:** final weights (`.pt`), the config, the confusion matrix.
- One result file per finished run; `results/results_log.csv` is built from them by script **(Phase 1:
  EXP-0, EVAL-3)**. Figures and tables are made from that file by script, never by hand.

---

## Change log
| Version | Date | Change | Approved by |
|---|---|---|---|
| 1.0.0 | 2 Nov 2026 | First freeze: circuit v2 + chain (D6, D7), batched FedAvg (D3), capture column and capture-disjoint split announced for Phase 1 | Kareem, Sheghaf, Nouran, Ganna |
| 1.1.0 | 5 Nov 2026 | Section 4: post-quantum channel API (`fqml/pq`, D15): settings files, key files, `Link` API for E7, error types. The frozen choice (ML-KEM-768, ML-DSA-65, liboqs 0.16.0) is unchanged and is the default | Nouran, Sheghaf (PR #12) |
| 2.0.0 | 16 Nov 2026 | Phase 0 amendments. Section owners follow the new areas. **1:** cleaner v1 file (`row_id`, `file`, `file_seq`, `row_index`, `dup_group`, `conflict`, `sample_rate`, optional `ts`; fixed row order; duplicates marked, not deleted), v0 file retired, label-map variants (`c7m`), protocols A / B / C and fold manifests (`fqml-folds/1`) replace the capture-disjoint split, preprocessing fitted per fold. **2:** `entangler="none"`, `readout="linear"` (the control is always `none` + `linear`, compared with `chain` + `linear`), model size setting and MLP size ladder. **3:** sites split, one-type-per-client split and local-only mode (signatures), partition path carries protocol and fold, real-data FedAvg equivalence check. **5:** run ID carries protocol and fold; 5 folds × 3 seeds replaces "seeds 0, 1, 2 on one split" | Ganna, Kareem, Sheghaf, Nouran (recorded in the approvals PR, Dec 2026) |
| 2.2.0 | 23 Nov 2026 | Section 3 (Kareem): `type_partition`, `sites_partition` (+ optional `groups`) implemented (FED-3); `mode="local"`, `FedResult.client_params`, `fqml.fl.unseen` (FED-7); `evaluate(..., families=)`, `predict_proba`, `FedResult.final_val`, `run_fedavg(..., families=)` (FED-1); label attacks (FED-2). Existing calls unchanged | Ganna, Kareem, Sheghaf, Nouran (recorded in the approvals PR, Dec 2026) |
| 2.3.0 | 24 Nov 2026 | Section 3 (Kareem): `run_fedavg(..., aggregator=, attack=, malicious=)` and `fqml.fl.robust` (median, trimmed mean) (FED-6). Existing calls unchanged | Ganna, Kareem, Sheghaf, Nouran (recorded in the approvals PR, Dec 2026) |
| 2.4.0 | 24 Nov 2026 | Section 2.2 (Nouran): finite-shot mode of `TorchVQC` (`shots`, `shot_grad`, `probs`, `shot_generator`, `shot_max_rows`; Q-1). Default behaviour unchanged. Duplicate per-sample-weights line removed. (Written 21 Nov as 2.1.0; renumbered after 2.2.0 and 2.3.0 were merged first) | Nouran + reviewer of #21 |
| 2.5.0 | 2 Dec 2026 | Section 1.3 (Ganna): per-fold preprocessing implemented as specified in DATA-6 (`fqml.data.preprocess`: `fit`, `Preprocessor`, settings files `results/preprocess/<dataset>_<protocol>_f<fold>.json`, format `fqml-preprocess/1`); `IAT` and `Number` excluded by default (35 features); `all` and `top8` feature sets | Ganna, Kareem, Sheghaf, Nouran (recorded in the approvals PR, Dec 2026) |
| 2.5.1 | 5 Dec 2026 | Section 1.3 (Ganna), additive: `settings_path(dataset, protocol, fold, out_dir, suffix="")` and `python -m fqml.data.preprocess ... --suffix <s>` write settings files `results/preprocess/<dataset>_<protocol>_f<fold><suffix>.json` (E0 protocol B sensitivity check, PREREG_E0 §7: suffix `.noTotRate`, fitted with `--exclude "IAT,Number,Tot sum,Rate"`). Existing calls and files unchanged | Pending (this PR) |
| 2.6.0 | 14 Dec 2026 | DATA-8b (spec #100). **1.1:** CICIoMT2024 cleaned file (`is_attack`, `cic_split`; MQTT `y` = −1; `evaluate()` skips `y` < 0 in the 8- and 7-class scores, counts them as attacks in the binary score). **1.2:** protocol C manifest (one fold, `train_from`, empty train and validation; `check_manifest` rule; `build-c`), protocol `S` named. **5:** protocol `S`; protocol C fold = the protocol A fold of the scored model (5 × 3 runs). Existing files, manifests and run IDs unchanged | Pending (this PR; needs all four, section 5 Sheghaf) |
| 2.7.0 | 24 Dec 2026 | Section 4 (Sheghaf), additive: `Listener.accept_sites(n)` (handshakes side by side), `Listener(handshake_timeout=10)` as a limit on the whole handshake, `Listener.refused`, handshake frames of at most 64 KB. The signature of `accept()` is unchanged, but it now has the same two limits: 10 s for the whole handshake (`handshake_timeout`) and 64 KB per handshake frame. `connect()` has the 64 KB limit too. `Link` and the bytes on the wire are unchanged | Pending (this PR) |
| 2.8.0 | 24 Dec 2026 | FED-8 (Kareem), additive; 2.7.0 is #111. **1.2:** protocol `S` built (`build-s`, `check_manifest` rule, `data/folds/ciciomt2024_S.json`). **5:** variant part `twolabs.<arm>`; `preliminary` and `trained_on` in the results log. The E0 runner does not take `S`. Existing files, manifests, calls and run IDs unchanged | Pending (this PR; needs all four) |
