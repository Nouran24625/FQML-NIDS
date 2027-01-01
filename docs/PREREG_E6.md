# E6 pre-registration: the Phase 1 quantum model on IBM hardware

| | |
|---|---|
| **Task** | E6 (hardware inference), extra task of the Phase 2 plan |
| **Author** | Nouran (AI and quantum ML) |
| **Sends the job** | Kareem (owner of the IBM account, `docs/ACCOUNTS.md`); he also runs the timing test (§3) |
| **Writes the E6 script** | Nouran (`experiments/e6_hardware.py`, it loads the E0 weights and rows); reviewer Kareem |
| **Reviewers** | Kareem, Sheghaf, Ganna (all four approve before the job) |
| **Version** | Draft, 29 Dec 2026; revised 31 Dec after Sheghaf's and Kareem's reviews of #131. The rules and the reviewed E6 script are merged first; the values known only later come in the order of §8 (timing test, then a follow-up pull request that changes only §8 and §9, then the row draw, then the job). Later changes go in §9 |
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
  1. Keep one row per distinct 8-feature input vector (the one with the lowest `row_id`), so no circuit runs twice.
  2. For each of the 8 families in label-map order, draw `n_per_family` rows uniformly without replacement with `numpy.random.default_rng(6)`, one generator for the whole draw, families in that order. A family with fewer distinct input vectors than `n_per_family` gives all of them; no other family gets more rows in its place, the unused QPU time is kept, and the count per family is reported. If this brings the total below 160 rows, E6 is a pilot (§3).
  3. Nouran draws **once**, after the §8 and §9 update with `n_per_family` is merged, and commits the list (`row_id`, family, native label, `conflict`, twin flag from `fqml.exp.e0.twin_mask_of_fold`) to `configs/e6/rows_A_f0.json`, with the draw script and the list's SHA-256 in the same commit, **before the job is sent**. That commit's hash is recorded once it exists (§8 step 4). The list is never redrawn.
- **Run order on the chip.** The rows are shuffled with `numpy.random.default_rng(6)` (after the draw), so slow drift during the job does not fall on one family.
- **Equal rows per family** is chosen because the main measure (§4) is agreement between hardware and simulation, and each family's readout qubit should be tested on the same number of rows. The subset is therefore not the test block: no score on it is an E0 score or is compared with one.

## 2. Circuit, chip and execution

- **Circuit.** `fqml.quantum.qiskit_circuit.build_vqc(8, 3, "chain", 2)`, the circuit that CI checks against `TorchVQC`. The trained angles are bound first; the 8 inputs stay as parameters, so the chip runs one transpiled circuit and only the inputs change per row. All 8 qubits are measured.
- **Estimated success.** The product of (1 − error) over every gate **and every measurement** of the transpiled circuit, from that day's calibration (the Spike S4 measure, with the measurements counted). A transpiled circuit in which any gate or measurement has no error value in the calibration is **rejected**, so an uncalibrated gate is never counted as perfect. `spikes/s4_hw_transpile.success_estimate` skips such gates; it stays as it is so that S4 can be re-run, and the E6 script has its own strict version, with a test that a missing error rejects the circuit.
- **Chip and transpiling, in this order.** Qiskit optimization level 3 (D7).
  1. **Best seed on each chip.** The candidates are `ibm_fez`, `ibm_kingston` and `ibm_marrakesh` (Heron, D7). A candidate that the instance does not list on the day of the job, or that is offline or under maintenance, is skipped; on 31 Dec 2026 the instance listed only `ibm_kingston` and `ibm_fez` (Heron r2, 156 qubits; Kareem's check on #131). For each candidate left, transpile with transpiler seeds 0–9 and drop the rejected circuits. Of the rest, keep the one with the fewest two-qubit gates; ties go to the higher estimated success, then to the lower seed. A chip with no circuit left is skipped.
  2. **Then compare the chips.** The chip whose kept circuit has the highest estimated success is used; an exact tie goes to D7's order (Marrakesh, Kingston, Fez).
  3. If no chip is left, the job is held and this file is amended before anything is sent. Expected from S4: 21 two-qubit gates and no SWAPs (chain). If the chosen circuit has more than 21 two-qubit gates, the job is not sent and the cause is written in §9 first.
- **Execution.** `qiskit_ibm_runtime.SamplerV2`, **1,024 shots per row** (E5), dynamical decoupling off, gate and measurement twirling off (set explicitly, not left to defaults), no other error suppression. One job.
- **Readout calibration circuits** in the same job: all qubits in |0⟩ and all in |1⟩ (an X on every qubit), 1,024 shots each, once at the start of the job and once at the end (4 circuits). They run **on the same 8 physical qubits as the chosen circuit**, each measured into the same classical bit as in that circuit, so that a and b in §4 belong to the qubits that read the model. The E6 script checks, before sending, that the four calibration circuits measure exactly those physical qubits in that order.
- **Bit order.** Qiskit numbers qubits little-endian. ⟨Z_q⟩ is computed per qubit index from the counts, never from raw bitstring positions (`fqml/quantum/qiskit_circuit.py`). The E6 script has a test that the counts-to-⟨Z⟩ step gives the `TorchVQC` values on Qiskit's `StatevectorSampler` (no chip, no new library).
- **Output layer.** Classical, on the measured ⟨Z⟩: logits = scale · ⟨Z⟩ + bias, prediction = argmax, attack score = 1 − P(Benign) from the softmax, as in E0.

## 3. QPU allowance and number of rows

The IBM Open plan gives 10 minutes (600 s) of QPU time per rolling 28 days, shared by all chips of the instance; unused time does not carry over. On 31 Dec 2026 the full 600 s were left and no job had been run (Kareem, #131 and the team chat; `docs/ACCOUNTS.md` dates from 20 Oct). The number of rows follows from a small timing test that Kareem runs before the job.

- **Timing test.** Run after the Gate 1 sign-off is recorded, like the job itself (#122, rule 3), on the circuit that the §2 rule picks that day, at 1,024 shots, in one job: **10 input vectors drawn uniformly from [0, π]⁸** with `numpy.random.default_rng(6)`, no dataset row. QPU time depends on the shots and the circuit, not on the input angles, so no CICIoT2023 row runs on a chip before the E6 job. The outputs of the timing test are not used for anything.
- `s_row` = QPU seconds per row at 1,024 shots: `(usage − t_job) / 10`, with `usage` the timing job's reported QPU seconds and `t_job` the fixed time per job in IBM's run-time estimate (2 s, as Kareem reads IBM's guide in his review of #131), so that the fixed cost is not spread over 10 rows. **Open: Kareem's result.**
- `B` = QPU seconds left on the instance **after the timing test**, read on the platform when `n_per_family` is set. Kareem reads it again just before the job is sent and records that reading with the job (§8 step 5): if the balance then cannot pay for the rows already drawn under the 80% share, the job waits until the 28-day window has room, and the rows are not redrawn. **Open.**
- The job may use at most 80% of `B`, so that an underestimated `s_row` does not leave the job cut off. The 4 calibration circuits count as 4 rows, and the job's fixed time `t_job` is taken off first.
- **Rule:** `n_per_family = min(100, floor(((0.8 · B − t_job) / s_row − 4) / 8))`. With IBM's estimate (`s_row` about 0.36 s) and the full 600 s left, the rule gives the cap of 100; it still gives 100 if a row takes 1.6 times as long, and 82 at twice as long. The value of `n_per_family`, `s_row` and `B` are written into this file (§8) before the list of rows is drawn.
- **Hold.** If the timing job's usage is at most `t_job` (so `s_row` is not positive), or the rule gives fewer than 1 row per family, the job is held and this file is amended before anything is sent. Neither case is a pilot.
- **Minimum.** At 20 rows per family (160 rows), the 95% interval on an agreement of 0.90 is about ±0.047, just inside the margin of §5. From 1 to 19 per family (or fewer than 160 rows in total, §1), E6 is run as a **pilot**: everything in §4 is reported, but no conclusion of §5 is stated.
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
| Upper end < 0 | The chip changes the model's answers detectably **less** often than 1,024 simulated shots do. Before this is stated, the script and the shot arm are checked for an error; the report states it as found, with no effect of the hardware beyond shot noise. |
| Lower end ≤ 0 ≤ upper end, and upper end < δ | On [chip], the upper bound on the excess disagreement is below δ: the model's predictions match the simulation within δ, with no detectable effect of the hardware beyond shot noise. |
| Lower end > 0, and upper end < δ | The hardware changes some predictions, detectably but by less than δ. |
| Lower end ≥ δ | The hardware changes the model's predictions by at least δ beyond shot noise. |
| Any other interval (it contains δ) | Inconclusive at this number of rows. |

H-ro gets the same calculation and is reported beside H-raw; it cannot change the conclusion. In a pilot (§3), no row of this table is stated. Each conclusion holds for one model, one chip and one day; the report says so and does not generalise to other models, chips or Quantum Inspire's Tuna-17.

## 6. One job, and what happens if it fails

- **One job.** E6 is not re-run, and the chip, shots, rows or error handling are not changed, because of what the results show.
- **Technical failure** (the job errors, is cancelled, or returns fewer rows than sent): the same circuits are sent once more, on the same chip if it is available, otherwise on the next chip by the §2 rule. Every attempt, its job ID and its QPU seconds are recorded. Nothing from a failed attempt is used.
- **Allowance runs out** before a resubmission: the job waits until the 28-day window has room; nothing else changes.
- **No IBM access** (the account cannot be used, or the §2 rule leaves no chip) by Sat 16 Jan 2027: E6 gets a date in Phase 3, as the changes note of the Phase 2 plan, version 2 (#121), says for an IBM run that is not ready by 16 Jan. Running on Quantum Inspire's Tuna-17 instead, which `docs/SCOPE.md` allows, needs an amendment of this file approved by all four before any row runs: its SDK changes the Qiskit version (`docs/ACCOUNTS.md`), and its chip, gates and calibration differ from §2.
- **Analyses not listed in §4** (for example another readout correction, or a noisy simulation with the job's calibration, which needs `qiskit-aer` through a requirements PR and is in Phase 3) may be run later without the chip. They are labelled "after the results" and never replace §4 or §5.

## 7. Records

- The E6 script (`experiments/e6_hardware.py`, with tests) is merged on `main` before the job, through its own pull request with a reviewer from another area. The job is sent from a clean checkout of one commit that holds both the approved script and the frozen row list (§1 step 3).
- The IBM token comes from an environment variable only (`docs/ACCOUNTS.md`); it is never in code, a log or a result.
- Results in `results/e6/`: one result file with the commit, the weights SHA-256, the row list SHA-256, the chip, layout and calibration snapshot, the raw counts of every row and calibration circuit, the job ID and QPU seconds, and every arm of §4. The simulation arms are computed by the same script from the same row list.
- Results stay internal until the Gate 1 sign-off is recorded (`docs/SCOPE.md`, #122); E6 runs after it in any case.

## 8. Values added after this file is merged

Approving the rules does not wait for the values that are only known later (Ganna's and Kareem's reviews of #131). The steps come in this order:

1. This file and the reviewed E6 script (`experiments/e6_hardware.py`) are merged. Once the Gate 1 sign-off is recorded in `docs/DECISIONS.md` and `CONTEXT.md`, Kareem runs the timing test on synthetic inputs (§3).
2. **Before the draw**, a follow-up pull request that changes only this section and §9 adds the timing result, `s_row`, `B` after the timing test and `n_per_family`, logged with its date in §9, and is merged.
3. Nouran draws the rows once and commits the list and its SHA-256 (§1 step 3), in a clean commit that holds both the approved script and the frozen list. The job is sent from that commit.
4. The commit hash of step 3 is recorded once it exists: in the E6 result file, and in §9 with the next change.
5. Kareem reads the balance again just before submission and records it with the job, in the result file. If it is not enough, the job waits until the 28-day window has room, without redrawing the rows.

| Item | Value | Who |
|---|---|---|
| IBM account usable | **usable on 31 Dec 2026:** 600 s (100%) left, no workloads; through Qiskit Runtime the instance lists `ibm_kingston` and `ibm_fez` as operational, `ibm_marrakesh` not listed (#131). Checked again on the day of the timing test and of the job | Kareem |
| Timing test date, after the Gate 1 sign-off is recorded | **open** | Kareem |
| Timing test: chip, job ID, reported QPU seconds, `t_job` used | **open** | Kareem |
| `s_row` (§3) | **open** | Kareem |
| `B` after the timing test and `n_per_family` from the §3 rule (step 2) | **open** | Kareem |
| Balance read just before submission (step 5, recorded with the job) | **open** | Kareem |
| Margin δ = 0.05, the 80% share of `B`, the 20-row minimum and the 100-row cap | agreed by Kareem and Ganna (#131); Sheghaf in review | all four |
| `experiments/e6_hardware.py` merged on `main` (§7, step 1) | **open** | Nouran writes, Kareem reviews |
| Row list commit hash (step 4, recorded after the commit exists) | after the draw | Nouran |
| Gate 1 sign-off recorded in `docs/DECISIONS.md` and `CONTEXT.md` (before step 1's timing test) | **open** | Nouran |

## 9. Changes after this version

| Date | Section | Change | Reason |
|---|---|---|---|
| 29 Dec 2026 | all | First draft, written before any E6 hardware row was run. **Disclosure:** the simulated E0 scores of `vqc` (protocol A, all folds, exact and 1,024 shots) had been seen; E6 compares the chip with the simulation of the same model on the same rows, so those scores do not enter any E6 measure | — |
| 31 Dec 2026 | 2 | Calibration circuits on the same physical qubits as the chosen circuit; one order for the rules (best seed on each chip, then compare chips); a circuit with a missing gate or measurement error is rejected, and measurements count in the estimated success | Sheghaf's review of #131. No E6 hardware row had been run |
| 31 Dec 2026 | header, 1, 3, 6, 8 | Timing test on 10 random input vectors, not dataset rows, after the Gate 1 sign-off, with `s_row` net of the fixed time per job (row draw step 1 and the timing-row questions of §8 removed); account check by Kareem; fallback without IBM access; Nouran writes the E6 script, Kareem reviews it; the reference to a version 3 of the Phase 2 plan removed (the plan on `main` is version 2, #121) | Kareem's review of #131. The timing test had not been run; no E6 hardware row had been run |
| 31 Dec 2026 | 2, 3, 8 | Account check recorded (600 s left, `ibm_kingston` and `ibm_fez` listed, `ibm_marrakesh` not); an unlisted, offline or maintenance candidate is skipped and the S4 rule applies to the rest; with none left the job is held and this file amended | Kareem's comments on #131 (dashboard and Qiskit Runtime checks, 31 Dec). No QPU time had been used |
| 1 Jan 2027 | header, 1, 3, 5, 8 | §5: an interval wholly below 0 gets its own row, and the match row reads as an upper bound below δ; §3: hold (not a pilot) if the timing usage is at most `t_job` or the rule gives fewer than 1 row per family; `B` is the balance after the timing test, checked again before the job without redrawing rows; §1: a family with too few distinct inputs gives all it has; §8: its values come in a follow-up pull request after the rules are merged | Kareem's and Ganna's comments on #131 (31 Dec). The timing test had not been run; no E6 hardware row had been run |
| 1 Jan 2027 | header, 1, 3, 5, 7, 8 | The order written out in §8 (rules and script merged; Gate 1 recorded, then the timing test; §8 and §9 update before the draw; one draw and a clean commit with script and list; commit hash recorded after it exists; balance read again and recorded with the job); §5: "at least δ" where the lower end is ≥ δ | Kareem's review of #131 (1 Jan). The timing test had not been run; no E6 hardware row had been run |
