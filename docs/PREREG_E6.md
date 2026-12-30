# E6 pre-registration: the Phase 1 quantum model on IBM hardware

| | |
|---|---|
| **Task** | E6 (hardware inference), extra task of the Phase 2 plan |
| **Author** | Nouran (AI and quantum ML) |
| **Sends the job** | Kareem (owner of the IBM account, `docs/ACCOUNTS.md`) |
| **Reviewers** | Kareem, Sheghaf, Ganna (all four approve before the job) |
| **Version** | Draft, 29 Dec 2026. Three values are still open (§3, §8); they are filled in this file before it is merged. Later changes go in §9 |
| **Depends on** | D6, D7 (circuit v2, chain, transpiling), E5 (1,024 shots at test time), D8a, D9, DATA-6, `docs/PREREG_E0.md` (the model and its thresholds), D14 (records), `docs/SCOPE.md` (minimum thesis item 4; the hardware run waits for the Gate 1 sign-off, #122 rule 3) |

## 0. Purpose

E6 answers one question:

> When the Phase 1 quantum model (`vqc`, trained in simulation) is run on an IBM Heron chip, do its predictions stay the same as in simulation, beyond what 1,024 shots alone would change?

This file fixes, before any hardware row of E6 is run, which model and which rows go on the chip, how the chip and the circuit are chosen, how many rows the QPU allowance pays for, what is compared, and what is concluded in each case. A large drop is a valid result, as is no drop. E6 says nothing about quantum advantage: the model was trained classically in simulation, and E0 decides how it compares with classical models (`docs/PREREG_E0.md`). E6 measures only what the hardware does to a fixed model.

Any change after this file is merged is recorded in §9 with its date and reason, and the E6 report lists every change.

## 1. Model and rows

- **Model.** The `vqc` of E0 run `E0-ciciot2023-vqc-c8.top8-A-f0-s0`: chain entangler, circuit version 2, local readout, 3 layers, 8 qubits, 8 classes, 64 parameters, trained exactly (E5). Fold 0 and seed 0 are fixed here because fold 0 is the fold of PRIV-4 and the membership-inference plan, and seed 0 is the tuning seed. The choice is made without any hardware result. Its simulated E0 scores were seen before this file was written (disclosed in §9).
- **Weights.** Loaded with `fqml.exp.e0.load_saved_model` from the run's `weights` file on the workstation, as protocol C does. The E6 result records the file's SHA-256 and writes the 48 angles, 8 scales and 8 biases into the result file, so the circuit can be rebuilt without the workstation.
- **Inputs.** Fold 0's protocol A DATA-6 preprocessing as stored in `results/preprocess/` (top 8 features, scaled to [0, π]), the same inputs the E0 run used. Nothing is refitted.
- **Rows: drawn once, from the protocol A fold 0 test block.**
  1. Remove the rows of the timing test (§3) by `row_id`.
  2. Keep one row per distinct 8-feature input vector (the one with the lowest `row_id`), so no circuit runs twice.
  3. For each of the 8 families in label-map order, draw `n_per_family` rows uniformly without replacement with `numpy.random.default_rng(6)`, one generator for the whole draw, families in that order.
  4. Commit the list (`row_id`, family, native label, `conflict`, twin flag from `fqml.exp.e0.twin_mask_of_fold`) to `configs/e6/rows_A_f0.json`, with the draw script and the list's SHA-256 in the same commit, **before the job is sent**. The list is never redrawn.
- **Run order on the chip.** The rows are shuffled with `numpy.random.default_rng(6)` (after the draw), so slow drift during the job does not fall on one family.
- **Equal rows per family** is chosen because the main measure (§4) is agreement between hardware and simulation, and each family's readout qubit should be tested on the same number of rows. The subset is therefore not the test block: no score on it is an E0 score or is compared with one.

## 2. Circuit, chip and execution

- **Circuit.** `fqml.quantum.qiskit_circuit.build_vqc(8, 3, "chain", 2)`, the circuit that CI checks against `TorchVQC`. The trained angles are bound first; the 8 inputs stay as parameters, so the chip runs one transpiled circuit and only the inputs change per row. All 8 qubits are measured.
- **Chip.** One of `ibm_fez`, `ibm_kingston`, `ibm_marrakesh` (Heron, D7). On the day of the job, the circuit is transpiled for each of the three and the one with the highest estimated success (the Spike S4 measure, `spikes/s4_hw_transpile.success_estimate`, on that day's calibration) is used. A chip that is offline or in maintenance is skipped. If none of the three is listed, the job is not sent and this file is amended.
- **Transpiling.** Qiskit optimization level 3 (D7), transpiler seeds 0–9; the seed with the fewest two-qubit gates is kept, ties broken by the higher estimated success. Expected from S4: 21 two-qubit gates and no SWAPs (chain). If the kept circuit has more than 21 two-qubit gates, the job is not sent and the cause is written in §9 first.
- **Execution.** `qiskit_ibm_runtime.SamplerV2`, **1,024 shots per row** (E5), dynamical decoupling off, gate and measurement twirling off (set explicitly, not left to defaults), no other error suppression. One job.
- **Readout calibration circuits** in the same job: all qubits in |0⟩ and all in |1⟩ (an X on every qubit), 1,024 shots each, once at the start of the job and once at the end (4 circuits).
- **Bit order.** Qiskit numbers qubits little-endian. ⟨Z_q⟩ is computed per qubit index from the counts, never from raw bitstring positions (`fqml/quantum/qiskit_circuit.py`). The E6 script has a test that the counts-to-⟨Z⟩ step gives the `TorchVQC` values on Qiskit's `StatevectorSampler` (no chip, no new library).
- **Output layer.** Classical, on the measured ⟨Z⟩: logits = scale · ⟨Z⟩ + bias, prediction = argmax, attack score = 1 − P(Benign) from the softmax, as in E0.

## 3. QPU allowance and number of rows

The IBM Open plan gives 10 minutes of QPU time per rolling 28 days (`docs/ACCOUNTS.md`, checked 20 Oct). The number of rows follows from Kareem's timing test, run before this file on rows outside the fixed set (Phase 2 plan v3).

- `s_row` = QPU seconds per row at 1,024 shots, from the timing test's job usage, on the same circuit and a Heron chip. **Open: Kareem's result (due Tue 29 Dec).**
- `B` = QPU seconds left on the instance when the job is sent, read on the platform. **Open: read on the day.**
- The job may use at most 80% of `B`, so that an underestimated `s_row` does not leave the job cut off. The 4 calibration circuits count as 4 rows.
- **Rule:** `n_per_family = min(100, floor((0.8 · B / s_row − 4) / 8))`. The value of `n_per_family`, `s_row` and `B` are written into this file (§8) before the list of rows is drawn.
- **Minimum.** At 20 rows per family (160 rows), the 95% interval on an agreement of 0.90 is about ±0.047, just inside the margin of §5. Below 20 per family, E6 is run as a **pilot**: everything in §4 is reported, but no conclusion of §5 is stated.
- **Cap.** Above 100 per family (800 rows; about ±0.021 at 0.90) more rows add little, and the rest of the allowance is kept.

95% Wilson interval half-widths on an agreement rate, for reference:

| Rows (per family) | at 0.80 | at 0.90 | at 0.95 |
|---|---|---|---|
| 80 (10) | 0.087 | 0.067 | 0.051 |
| 160 (20) | 0.062 | 0.047 | 0.035 |
| 240 (30) | 0.050 | 0.038 | 0.028 |
| 400 (50) | 0.039 | 0.030 | 0.022 |
| 800 (100) | 0.028 | 0.021 | 0.015 |

## 4. What is compared

Every arm uses the same rows, the same weights and the same output layer.

| Arm | What it is | Where |
|---|---|---|
| **S-exact** | exact ⟨Z⟩ (`TorchVQC`, no shots): the model as E0 scored it | simulation |
| **S-1024** | 1,024 shots per row, repeated 20 times with generators seeded 10,001–10,020 (E0's `SHOT_SEED` + r) | simulation |
| **H-raw** | the chip's counts, nothing corrected (**primary**) | hardware |
| **H-ro** | H-raw with each qubit's readout error removed from the calibration circuits (mean of start and end): ⟨Z⟩ = (⟨Z⟩_raw − (a + b − 1)) / (a − b), with a = P(read 0 \| prepared 0) and b = P(read 0 \| prepared 1) | hardware, corrected offline |

**Primary measure: agreement with the simulated model.** For row i, h_i = 1 if H-raw predicts the same class as S-exact; s_i = the share of the 20 S-1024 repeats that predict the same class as S-exact. The **excess disagreement** is D = mean(s_i − h_i): how much more often the chip changes the model's answer than 1,024 shots alone do. 95% interval by resampling rows (10,000 bootstrap resamples, `numpy.random.default_rng(6)`), percentile method.

**Reported, never used for the conclusion:**
- Agreement of H-raw, H-ro and S-1024 with S-exact (Wilson intervals), per family as well.
- D for H-ro.
- ⟨Z⟩ error: root-mean-square difference from S-exact over rows and qubits, for H-raw, H-ro and S-1024; and per qubit the slope of hardware ⟨Z⟩ on exact ⟨Z⟩ (fit through 0). Noise is expected to pull ⟨Z⟩ toward 0, a slope below 1.
- On the subset, for every arm: 8-class and 7-class (`c7m`) macro-F1, unweighted; attack recall at the E0 run's **1,024-shot** 1% and 0.1% FPR thresholds (`test_shots.metrics.thresholds` of the E0 result, fitted on fold 0 validation benign rows), with the false-positive rate each threshold reaches on the subset's benign rows. With 20–100 benign rows these rates are coarse, and the report says so.
- Readout drift: a and b at the start against the end of the job.
- The chip, its layout, two-qubit gate count, depth, estimated success, calibration time, job ID and QPU seconds used.

## 5. Conclusion rule

Margin δ = 0.05: the chip may change the model's answer on at most 5 more rows in 100 than shot noise does. **Proposed value, to agree in review.**

| 95% interval of D (H-raw) | Conclusion stated in the E6 report |
|---|---|
| Lower end ≤ 0 and upper end < δ | On [chip], the model's predictions match the simulation within δ: no detectable effect of the hardware beyond shot noise. |
| Lower end > 0 and upper end < δ | The hardware changes some predictions, detectably but by less than δ. |
| Lower end ≥ δ | The hardware changes the model's predictions by more than δ beyond shot noise. |
| Any other interval | Inconclusive at this number of rows. |

H-ro gets the same calculation and is reported beside H-raw; it cannot change the conclusion. In a pilot (§3), no row of this table is stated. Each conclusion holds for one model, one chip and one day; the report says so and does not generalise to other models, chips or Quantum Inspire's Tuna-17.

## 6. One job, and what happens if it fails

- **One job.** E6 is not re-run, and the chip, shots, rows or error handling are not changed, because of what the results show.
- **Technical failure** (the job errors, is cancelled, or returns fewer rows than sent): the same circuits are sent once more, on the same chip if it is available, otherwise on the next chip by the §2 rule. Every attempt, its job ID and its QPU seconds are recorded. Nothing from a failed attempt is used.
- **Allowance runs out** before a resubmission: the job waits until the 28-day window has room; nothing else changes.
- **Analyses not listed in §4** (for example another readout correction, or a noisy simulation with the job's calibration, which needs `qiskit-aer` through a requirements PR and is in Phase 3) may be run later without the chip. They are labelled "after the results" and never replace §4 or §5.

## 7. Records

- The E6 script (`experiments/e6_hardware.py`, with tests) is merged on `main` before the job, through its own pull request with a reviewer from another area. The job is sent from a clean checkout of that commit.
- The IBM token comes from an environment variable only (`docs/ACCOUNTS.md`); it is never in code, a log or a result.
- Results in `results/e6/`: one result file with the commit, the weights SHA-256, the row list SHA-256, the chip, layout and calibration snapshot, the raw counts of every row and calibration circuit, the job ID and QPU seconds, and every arm of §4. The simulation arms are computed by the same script from the same row list.
- Results stay internal until the Gate 1 sign-off is recorded (`docs/SCOPE.md`, #122); E6 runs after it in any case.

## 8. Before the job (filled in before this file is merged)

| Item | Value | Who |
|---|---|---|
| Timing test: chip, shots, rows timed and their `row_id`s, QPU seconds from the job usage | **open** | Kareem |
| Timing test: were its rows' predictions looked at? (If yes, it is written in §9) | **open** | Kareem |
| `s_row` (§3) | **open** | Kareem |
| IBM account still active and the three chips listed (the platform showed a trial ending about 18 Nov) | **open** | Kareem |
| `B` on the day of the job, and `n_per_family` from the §3 rule | **open** | Kareem |
| Margin δ = 0.05, the 80% share of `B`, the 20-row minimum and the 100-row cap | proposed; agreed in review | all four |
| Who writes `experiments/e6_hardware.py` | to agree | Nouran, Kareem |
| Row list committed (§1 step 4), commit hash | after `n_per_family` | Nouran |
| Gate 1 sign-off recorded in `docs/DECISIONS.md` and `CONTEXT.md` | planned Wed 30 Dec | Nouran |

## 9. Changes after this version

| Date | Section | Change | Reason |
|---|---|---|---|
| 29 Dec 2026 | all | First draft, written before any E6 hardware row was run. **Disclosure:** the simulated E0 scores of `vqc` (protocol A, all folds, exact and 1,024 shots) had been seen; E6 compares the chip with the simulation of the same model on the same rows, so those scores do not enter any E6 measure | — |
