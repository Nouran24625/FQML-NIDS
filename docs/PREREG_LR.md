# FQML-NIDS: learning-rate and entanglement test, rules written before the runs

**Owner:** Kareem (federated) · **Reviewer:** Nouran (models, E0) · **Status:** proposed, 28 Dec 2026. No run of this
test exists. The rules count once all four members have approved them.
**Runs:** 270, on the university workstation, after this file is on `main`. `docs/SCOPE.md` places the federated
experiment after Gate 1. Starting earlier needs the team's separate agreement, and nothing is reported before Gate 1.
**Reading:** Thu 14 Jan 2027, giving one table and one conclusion per question.

## 1. Questions
On whole-family sites, the VQC trained with FedAvg detects attacks unreliably. In the Phase 1 finals (protocol A,
DATA-6 inputs, `results/fed_final/summary/`) its attack recall at 1% false alarms was 0.443 ± 0.324 over 15 runs, from
0.06 to 0.92, and 9 of the 15 runs were below 0.5. The same model trained centrally reached 0.945 ± 0.089, and
`mlp_p64` under the same FedAvg 0.974 ± 0.009.

Those runs used the learning rates that E0 chose for centralised training: 0.018 to 0.040 for the VQC, and 0.0009 to
0.0064 for `mlp_p64`. No rate was ever chosen for federated training.

- **Q1, learning rate:** does a lower learning rate make the federated VQC detect attacks more reliably on whole-family
  sites?
- **Q2, entanglement:** when every circuit gets the same choice of rates, does the entangled circuit (`vqc_lin`) detect
  attacks better or worse than the same circuit without entanglement (`vqc_noent`)? The two have the same readout and
  the same number of parameters (120), so the CNOT gates are the only difference. In E0's centralised comparison no
  difference between them was detected. Neither has been run federated on DATA-6 inputs.

## 2. What was already known when these rules were written
- All Phase 1 results above, including the test-block scores of every fold and seed. The values in section 5 were
  proposed after seeing them.
- On the older stand-in inputs, validation block, the VQC at rate 0.003 was still unstable here: 0.52 ± 0.16, with 5 of
  15 runs at 0.23 to 0.38 (`results/FED_FIRST_PASS.md` §0b).

## 3. Runs
| Setting | Value |
|---|---|
| Models, Q1 | `vqc` (64 parameters) and `mlp_p64` (59 parameters) |
| Models, Q2 | `vqc_lin` and `vqc_noent` (120 parameters each) |
| Learning rates | 0.001, 0.003 and 0.01, the same three for every model |
| Training | Q1: centralised (`central`), and FedAvg on whole-family sites (`sitesfam`). Q2: FedAvg only |
| Folds and seeds | protocol A, folds 0 to 4, seeds 0 to 2 |
| Total | Q1: 2 models × 3 rates × 2 ways of training × 15 = 180 runs. Q2: 2 models × 3 rates × 15 = 90 runs |

- Everything else is as in the Phase 1 finals (`experiments/fed_final.py`): DATA-6 top 8, 5,000 rows per attack type,
  10 sites, 100 rounds of 50 steps, batch 64, and thresholds from the validation block. The 1,024-shot scores are
  skipped (`--test-shots 0`), because the question is about training.
- **For Q1 the Phase 1 rate is the fourth point.** Its 15 runs per model and setting are reused, not repeated, if this check
  passes: `vqc` and `mlp_p64`, fold 0, seed 0, are run again at their Phase 1 rates from the same commit as this test.
  Attack recall at 1% false alarms must agree within 0.01 with Phase 1 for both models and both ways of training. Otherwise
  the Phase 1 rate is run again for all folds, seeds and both Q1 models (60 more runs), and those runs are used instead.
- The list is made by `scripts/workstation/make_fed_lr_tasks.sh`. Each rate has its own folder, because the run ID does
  not carry the rate. All runs come from one clean checkout of one commit (D14).
- The Q1 tasks run first. If time runs out, Q2 is left out and Q1 is not affected.
- A failed run is repeated with the same command. No rate, fold or seed is added or removed after the first run.

## 4. Choosing a rate
For each model, way of training and fold, the chosen rate is the one of the three with the highest **validation** 8-class
macro-F1, averaged over the three seeds. If two are equal, the lower rate is taken. The test block is never used to
choose. Attack recall on the validation block is not stored in the result files, so the choice can't be made on it. A
rate that is best for macro-F1 may not be best for attack recall, and the report says so.

## 5. Decision rule
Both questions are decided by one measure: **attack recall at 1% false alarms on the test block, under FedAvg on
whole-family sites**. Runs are paired by fold and seed, giving 15 pairs per question. **A change counts when it is at
least 0.10, and an effect is shown when at least 10 of the 15 pairs change in the same direction.**

**Q1:** `vqc` at the chosen rate against its Phase 1 run.

| Pairs that change by at least 0.10 | Conclusion |
|---|---|
| Up in at least 10 of 15 | A lower learning rate makes the federated VQC detect more attacks here. |
| Down in at least 10 of 15 | A lower learning rate makes it detect fewer. |
| Anything else | No clear effect of the learning rate shown. This does not prove that there is none. |

**Q2:** `vqc_lin` against `vqc_noent`, each at its own chosen rate.

| Pairs that differ by at least 0.10 | Conclusion |
|---|---|
| `vqc_lin` higher in at least 10 of 15 | Entanglement helps the federated circuit detect attacks here. |
| `vqc_lin` lower in at least 10 of 15 | Entanglement makes it detect fewer. |
| Anything else | No clear effect of entanglement shown. This does not prove that there is none. |

**Why these values.** They were set for Q1 and are used unchanged for Q2. Two of the 15 Phase 1 runs are above 0.90,
so they can't rise by 0.10; at most 13 pairs can. If the rate had no effect and the new runs were random draws from
the 15 Phase 1 values, 10 or more pairs would rise by 0.10 in about 0.5% of cases (400,000 simulated draws). Runs of one fold share their data, so this is a
guide and not a p-value.

## 6. What is reported
- One table: every model and way of training, the three rates, the chosen rate and, for Q1, the Phase 1 rate. Each cell has
  the mean ± sd over 15 runs of attack recall at 1% false alarms and of 8-class macro-F1, and the number of runs with
  attack recall below 0.5.
- `vqc` against `vqc_lin` as a description only: they differ in the readout and in the number of parameters.
- The pair counts of section 5 for each of the three rates, and for `mlp_p64`, as a description. They do not change the
  conclusion.
- Every rate is reported, whatever the outcome. If a model that decides a question misses any of its FedAvg
  runs on 14 Jan, that question is reported as unfinished, without a conclusion.

## 7. What this test does not do
- It does not change E0. The stop rule of `docs/PREREG_E0.md` §5 stands: the VQC is not re-tuned to change that outcome,
  and no E0 or Phase 1 number is replaced.
- It does not show that a quantum model is better than a classical one.
- It covers one dataset, protocol A and whole-family sites only.

## Amendments
Changes are dated rows here, approved before the runs they affect.

| Date | Section | Change | Reason |
|---|---|---|---|
