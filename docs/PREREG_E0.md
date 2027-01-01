# E0 pre-registration: how the centralised baselines are judged (EXP-1)

| | |
|---|---|
| **Task** | EXP-1 |
| **Author** | Nouran (AI and quantum ML) |
| **Reviewers** | Ganna, Kareem |
| **Version** | Final, 24 Nov 2026 (draft 1: 21 Nov). Fixed before any tuning; later changes go in §7 |
| **Depends on** | D8, D8a, D9, D11 part 1, D17 (accepted 19 Nov); D9 addition on `Number`, D11 part 2, D13, E5 (accepted Dec 2026); DATA-4 (quality report); DATA-6 (preprocessing spec); D16 and DATA-9 (protocol C) |

## 0. Purpose

E0 answers the Phase 1 question:

> On CICIoT2023, tested without data leakage, does the VQC detect attacks better than classical models of the same size, and how far is it from the best classical models?

This document fixes, before any model is tuned or any test block is scored, which data each result is measured on, which metrics decide the outcome, which comparisons are made, how "beats" is decided, and what is concluded in each case. Either outcome is a valid result: a win is reported as a win, a loss as a loss, and the leakage-free benchmark is a contribution in both cases.

Any change after Wed 25 Nov is recorded in §7 with its date and reason, and the E0 report lists every change.

## 1. Evaluation protocols

- **Protocol A (primary).** Time-blocked 5-fold split inside every attack type and the benign capture, gap 100 rows (D8a, `data/folds/ciciot2023_A.json`). All six primary comparisons (§3) are decided on protocol A only.
- **Protocol B (strict).** Unseen attack type within a family, 5 folds (`data/folds/ciciot2023_B.json`). Reported for every model with the same metrics and intervals; it can qualify a protocol A result but cannot create a win.
- **Protocol C (independent).** Train on CICIoT2023, test on the CICIoMT2024 classes shared with CICIoT2023 (Benign, DDoS, DoS, Recon, Spoofing). The protocol A models (one per fold and seed) are each scored on CICIoMT2024, giving five paired scores per model. Decision thresholds come from CICIoT2023 validation blocks; nothing is tuned on CICIoMT2024. Fallback, fixed now: if D16 or the feature-stability audit DATA-9 finds that some of a fold's top-8 features do not exist in CICIoMT2024 or do not carry over, the protocol C models are retrained under protocol A on the DATA-9 feature list (same tuned settings, labelled "C-features"); if the classes cannot be matched, C moves to Phase 2 and the E0 report says so.
- **Test data is locked.** Tuning and early stopping use validation blocks only. Each final configuration is scored on test blocks once, by script, and logged to MLflow and `results_log.csv`.
- **Replication.** 5 folds × 3 seeds (0, 1, 2). The fold is the unit of comparison; seeds are averaged within a fold. Run ID: `E0-{dataset}-{model}-{variant}-{protocol}-f{fold}-s{seed}`.

## 2. Metrics

All metrics are computed on test blocks, per fold and seed, by the EVAL-1 metrics module.

- **Deciding metrics** (used for the six comparisons in §3): 8-class macro-F1, and 7-class macro-F1 (`c7m`, DDoS and DoS merged) computed from the 8-class predictions (D17).
- **Reported metrics** (with intervals, never used to declare a win):
  - Attack recall at 1% and 0.1% FPR. Attack score = 1 − P(Benign); the threshold is chosen on the fold's validation block to give that FPR on validation benign rows, then applied unchanged to the test block (D11 part 1).
  - ROC-AUC of the attack score.
  - Mean detection over attack types: recall at the 1% FPR threshold for each of the 33 attack types, unweighted mean. Types with fewer than 100 test rows in a fold are flagged.
  - Protocol B: recall at the 1% FPR threshold on held-out attack types, and the share assigned to the right family (8-class and 7-class).
  - Per-class F1 and the confusion matrix.
  - Binary F1, for comparison with published work only.
- **Subsets.** Every metric is also reported on test rows with **no twin** and on rows with `conflict == 0`. A *twin* is a test row whose values on the 35 input features (§2, last item) are identical to a row anywhere in the fold's **training block** (all training rows, not only the training sample), computed with the DATA-4 feature keys (`fqml.data.quality.feature_set_keys`). DATA-4 measured 67–73% of protocol A test rows with a twin (56–65% under protocol B, folds 1, 2, 4), so the no-twin scores are the measure of what a model learned rather than memorised.
- **Ceiling.** Beside every 8-class and 7-class score the report shows the best score any model can reach given identical rows with different labels (DATA-4: 0.955 8-class, 0.997 `c7m` on protocol A test folds).
- **Shots (E5).** Every VQC is also scored with 1,024 shots at test time; reported beside its exact score, never used in §3.
- **Fixed for all models:** class weights ∝ 1/√(family count) (D11 part 1); the training sample per attack type, N = 5,000 for every model in §3 and on the ladder (D11 part 2); the 35 features without `IAT` and `Number` (D9 and its addition); the same per-fold preprocessing and top-8 features for every 8-feature model (DATA-6, fitted on each fold's training rows only); only 8-class models are trained, and the 7-class and binary results come from their predictions.

## 3. Primary comparisons

Six comparisons, all under protocol A, each on 8-class and 7-class macro-F1:

| # | Model | Rival | Question |
|---|---|---|---|
| 1, 2 | `vqc` | MatchedMLP (`mlp_p64`: same top-8 inputs, 64 parameters like `vqc`) | Is the VQC better than a classical network of equal size? |
| 3, 4 | `vqc` | RFF (Q-3: integer frequencies ≤ 3 per feature, linear output layer) | Is the VQC better than a classical model of the circuit's own frequency spectrum? |
| 5, 6 | `vqc_lin` | `vqc_noent` (same circuit without CNOTs, linear readout) | Does entanglement help? |

`vqc_lin` vs its own same-size twin `mlp_p120` (120 parameters) is reported as an extra comparison and does not count toward the six.

**Decision rule.**
1. Per fold, average each model's score over seeds 0, 1, 2. Take the paired difference d_k = model − rival for folds k = 1…5.
2. Test mean(d) = 0 with the corrected resampled t-test (Nadeau and Bengio, 2003): variance factor (1/5 + n_test/n_train), with n_test and n_train the fold's test-block and training-block row counts (not the training sample; §7, 1 Dec); 4 degrees of freedom; two-sided.
3. Adjust the six p-values with Holm's method at family-wise α = 0.05.
4. **Wins:** adjusted p < 0.05 and mean(d) > 0. **Loses:** adjusted p < 0.05 and mean(d) < 0. **Otherwise:** no detectable difference. A win with mean(d) < 0.01 is reported as "detectable but negligible".
5. Report mean(d), the 95% interval and the Bonferroni-level (99.17%) interval for every comparison, whatever the outcome.

Protocols B and C get the same calculation and are reported beside A; they do not change the outcome (§1).

## 4. Classical-equivalent size

The MLP size ladder (D11 part 2: 64, 120, 128, 256, 512, 1,000 and 3,000 parameters, 8-class, same top-8 inputs) gives a curve of score against parameter count. The VQC's classical-equivalent size is where its score falls on that curve.

1. Per fold, average each ladder model's 8-class macro-F1 over seeds.
2. Make the curve non-decreasing in parameter count (isotonic fit), so a noisy ladder point cannot create two answers.
3. Read off the parameter count at which the curve reaches the VQC's score, interpolating linearly in log(parameters) between neighbouring ladder points. Below the smallest point it is reported as "< 64"; above the largest as "> 3,000".
4. Report the median and the range over the five folds, for `vqc`, `vqc_lin` and `vqc_noent`, on 8-class and 7-class, under protocol A (the ladder runs under A only).

The gap to the best classical models (XGBoost and Random Forest on all 35 features and on the top 8, at N = 5,000 and N = 50,000) is reported per metric as a description, without a test.

## 5. Outcomes and stop rule

| Result of comparisons 1–4 under A | Conclusion stated in the E0 report |
|---|---|
| Wins over MatchedMLP and over RFF | The VQC beats classical models of equal size and of its own function class on this benchmark. |
| Wins over MatchedMLP only | The VQC beats an equal-size network, but a classical model of its function class does as well: the gain is not specific to the quantum circuit. |
| Wins over RFF only | Reported as found; checked against the size ladder before any interpretation. |
| No win over either | **Negative result:** under leakage-free testing the VQC shows no advantage over classical models of equal size or of its own function class. |

Comparisons 5–6 are reported on their own: entanglement helps, hurts, or shows no detectable effect.

**Stop rule.** A negative result is final for E0. The VQC is not re-tuned, re-designed or given a larger budget than the classical models to change the outcome; every model gets the same tuning budget (D11 part 2). Later phases (federation, attacks, privacy, hardware) continue as planned, because their questions do not depend on a quantum win.

## 6. Models in E0

| Group | Models |
|---|---|
| Quantum | `vqc` (chain entangler, local readout, 64 parameters), `vqc_lin` (chain, linear readout, 120), `vqc_noent` (no CNOTs, linear readout, 120); 3 layers (2 and 4 as a side check, D11 part 2); exact training, 1,024-shot test scores, and a shot-trained `vqc` subset (E5) |
| Matched classical | MatchedMLP (`mlp_p64`, and `mlp_p120` for the extra comparison), RFF |
| Size ladder | MLPs at 64, 120, 128, 256, 512, 1,000, 3,000 parameters |
| Reference classical | Logistic regression, MLP-large (2 × 256), XGBoost, Random Forest (all 35 features and top 8), each at N = 5,000 and N = 50,000 rows per attack type |

Tuning: 12 pre-committed trials per model per fold (`configs/tuning/`), best on that fold's validation block, early stopping on a fixed validation sample (D11 part 2). Protocol B reuses the setting chosen most often under A.

## 7. Changes after the final version

| Date | Section | Change | Reason |
|---|---|---|---|
| 24 Nov 2026 | 1, 2, 3, 4, 6 | Final version: 35 features (`Number` dropped, DATA-4); twin definition and ceiling (DATA-4); N, ladder rungs, tuning (D11 part 2); shot scores (E5); protocol C fallback via DATA-9; MatchedMLP named `mlp_p64` | Draft → final before any tuning; no result had been seen |
| 1 Dec 2026 | 3 | Rule 2 made explicit: n_train is the fold's training-block row count, not the training sample (r ≈ 1/3, not ≈ 62) | The EVAL-2 spec had read it as the training sample, which makes the test unable to declare any win or loss with five folds. Found in the EVAL-2 review; no E0 result existed (not even the stand-in first pass) |
| 3 Dec 2026 (**proposed**, needs the approval of all four before it counts as pre-registered) | 1, 6 | **Protocol B sensitivity check.** The six core models (`vqc`, `vqc_lin`, `vqc_noent`, `mlp_p64`, `mlp_p120`, `rff`) under protocol B, 5 folds × 3 seeds, on a top 8 **re-chosen by DATA-6 without `Tot sum` and `Rate`** (refitted per fold on the training rows, 33 features). Same N = 5,000, the same protocol A majority settings as the main protocol B runs (no new tuning), same metrics and intervals. Reported beside the main protocol B results, labelled "B, top 8 without `Tot sum`/`Rate`"; it never replaces them and cannot create or remove a win (§1). Run IDs: variant `c8.top8.noTotRate`. Needs an `--exclude` option in the E0 runner (it accepts only IAT and `Number` today). **Extra run time:** 90 runs, about 50 hours of run time (one ~1.1 h run per VQC, about 1–2 min per classical model; up to about 65 h if training runs as long as the slowest fold 0 trials), about 7–9 h on the workstation at 8 runs at a time; the DATA-6 refits take seconds. Estimate from the protocol A fold 0 seed-0 runs (jobs 639): per VQC one training (mean trial 1,305 / 1,840 / 1,436 s), one validation and one test pass (520–690 s each) and the 1,024-shot passes (1,010–1,240 s); B blocks average the same 9.36 M rows as A. | D9 outcome (3 Dec): with the top 8, unseen-type detection under protocol B depends on `Tot sum` and `Rate` (XGBoost, fold 0, validation: 0.974 → 0.787 → 0.492). The check measures how much of each core model's protocol B result rests on them. Proposed before any protocol B E0 run. Not before every E0 result: the 27 protocol A fold 0 seed-0 runs (internal, preliminary, test block scored) had been seen. |
| 3 Dec 2026 | 4 | Clarification of wording: a VQC score below the smallest ladder rung is reported as "below `mlp_p64` (59 parameters)" instead of "< 64". `mlp_p64` is the smallest rung and has 59 parameters with 8 inputs and 8 classes; the ladder uses each rung's actual parameter count. | A wording fix: no method, threshold or result changes. |
| 3 Dec 2026 (**superseded** by the 14 and 19 Dec rows; the 11 Dec date passed) | 1 | **Protocol C cut-off date.** Protocol C runs only if CICIoMT2024 is ready by Fri 11 Dec 2026: the shared classes are matched (D16), the features are checked (DATA-9, with the "C-features" fallback of §1), and the protocol A models are scored on it. If it is not ready by then, protocol C moves to Phase 2 and the E0 report says so. The rest of §1 on protocol C is unchanged. | Gate 1 and the E0 report are on Fri 18 Dec; §1 already moves C to Phase 2 if the classes cannot be matched, but sets no date. DATA-8a and D16 are not done (CONTEXT.md, 3 Dec) and no protocol C run exists, so no protocol C result was seen. |
| 14 Dec 2026 (**proposed**, needs the approval of all four before it counts as pre-registered) | 1 | **Protocol C cut-off moved** from Fri 11 Dec 2026 to **Wed 16 Dec 2026, 12:00**: protocol C is in the E0 report if its code (DATA-8b cleaner, protocol C manifest with its `check_manifest` rule, and the E0 runner's protocol C scoring path, with tests) is merged into `main` by then. Nothing else about protocol C changes (§1: protocol A models only, thresholds from the CICIoT2023 validation blocks, nothing tuned on CICIoMT2024). | DATA-8b was not ready by 11 Dec (spec #87, replaced by #100; code in #101). No protocol C result exists: no full protocol C run has been made. To check the code end to end, a smoke run (14 Dec, job 4015) scored `mlp_p64` and `vqc` (protocol A fold 0, seed 0) on a sample of 9,500 CICIoMT2024 rows (500 per type); its scores were printed in the job log. They are a pipeline check on a sample, not protocol C results, and are not reported. |
| 19 Dec 2026 (**amendment made after protocol C scoring began**; needs the approval of all four to be recorded; it is not a pre-registration) | 1 | **Protocol C cut-off: Wed 23 Dec 2026, 12:00 Cairo time (UTC+2)**, replacing the 16 Dec cut-off of the 14 Dec row, which passed with #101 still open. Protocol C is in the E0 report if, by then, (a) its code (DATA-8b cleaner, protocol C manifest with its `check_manifest` rule, and the E0 runner's protocol C scoring path, with tests; #101) is merged into `main`, and (b) all 90 protocol C runs are finished: the six core models (`vqc`, `vqc_lin`, `vqc_noent`, `mlp_p64`, `mlp_p120`, `rff`) × 5 folds × 3 seeds, each scoring the model of the protocol A run with the same fold and seed (all 15 protocol A runs of each core model finished on 12 Dec). These conditions hold whatever the scores. As §1 and §3 already say, protocol C is reported beside protocol A with the same calculation and cannot create or change a win. **The §1 "C-features" fallback is not used in Phase 1:** protocol C uses each fold's protocol A top 8 as stored, and the E0 report names this as a limitation. Everything else in §1 stands (protocol A models only, thresholds from the CICIoT2023 validation blocks, nothing fitted on CICIoMT2024). | **Disclosure: written after scoring began.** A smoke run (14 Dec, job 4015) scored `mlp_p64` and `vqc` (protocol A fold 0, seed 0) on a 9,500-row sample, a pipeline check that is not reported. The full protocol C run started on 19 Dec from #101's code (job 6003 for `vqc` fold 0 seed 0, arrays 6010 and 6017 for the other 89); job 6003's log printed that run's scores before this amendment was written, and the summary scores of all 90 runs were posted on #101 on 19 Dec, before any approval of it. **Why DATA-9 is deferred:** DATA-9 has no written spec or pass/fail thresholds yet (draft script in #105), and on 19 Dec the team decided to fix its thresholds in a §7 row approved by all four before running it. Choosing "C-features" now would be a choice made after the protocol C scores were seen, so the fallback is not used; DATA-9 is reported separately once its rule exists. Cut-off history: 11 Dec (proposed in #73, row of 3 Dec), 16 Dec (row of 14 Dec), 23 Dec (this row). |
| 24 Dec 2026 (**made after protocol C scoring began**; needs the approval of all four to be recorded; it is not a pre-registration) | 3 | **Rule 2 under protocol C.** A C run trains nothing: it scores the model of a protocol A run on CICIoMT2024. So n_train is the training block of the scored protocol A run (the same count as under A), and n_test counts the CICIoMT2024 test rows of the five shared families only (Benign, DDoS, DoS, Recon, Spoofing), not MQTT. Every C fold scores the same CICIoMT2024 rows, so under C the correction, which assumes a fresh test block per fold, is an approximation: the interval shows how much the five protocol A models vary on this one dataset, not the uncertainty from sampling its rows. As §1 and §3 already say, C is reported beside A and cannot create or change a win | Rule 2 defines both counts by fold blocks of one dataset, which do not exist under C. The compared scores are computed on the shared families alone; MQTT is scored binary only and enters no comparison. Agreed on #110 (Sheghaf and Nouran, 24 Dec), asked for in Kareem's review of #73 (24 Dec). **Disclosure: written after scoring began:** all 90 protocol C runs finished on 19 Dec, and their summary scores were posted on #101 and are in `docs/results_summary_2026-12-22.md` (22 Dec) |
| 31 Dec 2026 (**proposed**, needs the approval of all four before it counts; **written after protocol C was scored**, before any feature was compared between the two datasets) | 1 | **DATA-9 pass limits** (`docs/specs/DATA-9.md`). A feature passes if all four hold: (1) KS distance between the datasets, median over the 13 matched types of D16 (benign and 12 attack types), at most 0.30; (2) KS distance on benign rows at most 0.30; (3) at most 5% of CICIoMT2024 benign rows outside the 1st–99th percentile of CICIoT2023 benign rows; (4) mean recall of a one-feature tree drops by at most 0.10 from CICIoT2023 to CICIoMT2024. Every measure uses the same number of rows of a type from both datasets. "Not informative": mean recall below 0.25 inside CICIoT2023, with (1)–(3) met. "Undecided": a matched type has no rows in one dataset. **Two-lab run (FED-8):** comparable only if all eight inputs of protocol A fold 0 pass; "not informative" counts as passed, "fail" and "undecided" do not; no input is swapped, and otherwise the run is reported as "not comparable". Nothing in Phase 1 changes: no model is retrained and no protocol C score changes. | On 19 Dec the team decided to fix the thresholds in a §7 row approved by all four before running DATA-9. **Disclosure:** the protocol C scores were known (9.3–52.7% false alarms at the CICIoT2023 threshold for 1% false alarms; E0 report, Table 1b), and preliminary two-lab runs existed. The count of identical rows between the two datasets (#104) ran on 31 Dec, after the limits were written and before this row was approved; the limits did not change after it. The limits are judgement calls; the reasons are in the spec. The script has run on toy data only. |
