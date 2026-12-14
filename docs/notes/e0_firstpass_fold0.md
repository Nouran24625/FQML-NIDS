# E0 first pass, fold 0 (stand-in inputs) — pipeline check

**Date:** 2 Dec 2026 · **Owner:** Nouran · **Code:** `main` at `dc15aa4` (every result file records this commit,
no local changes) · **Where:** university workstation, Slurm jobs 471 (cache warm-up), 472 (23 runs), 473
(4 large tree runs), 495 (repeat run).

> **Not E0 results.** DATA-6 is not on `main` yet, so these runs use the labelled stand-in inputs and write to
> `results/e0_standin/`. They check the pipeline (crashes, run times, memory, tuning ranges). No score in this
> note is a finding, and none goes into the E0 report.

## What was run

Protocol A, fold 0, seed 0: every model in the pre-registered run list that tunes on this fold, 23 runs in
job 472 (the three VQCs, the MLP size ladder, RFF, and the reference models at N = 5,000 and N = 50,000).
Each seed-0 run trains the 12 committed tuning trials (`configs/tuning/<model>.yaml`), picks the best on the
validation block, and scores the test block once. The four largest runs (XGBoost and Random Forest at
N = 50,000) are in job 473 and are covered in a later part of this note.

## 1. Crashes

None. All 23 runs of job 472 ended `COMPLETED` with exit code 0 and wrote a result file with
`"status": "done"` (`sacct -j 472`). The cache warm-up (job 471) and the repeat run (job 495) also ended
with exit code 0.

## 2. Run times and memory

One run per row, 1 thread for PyTorch models, 2 threads for logistic regression, XGBoost and Random Forest
(2 CPUs and 8 GB requested per run). Peak memory is Slurm's `MaxRSS`.

| Model | Features | Rows per type | Run time | Peak memory |
|---|---|---|---|---|
| vqc | top 8 | 5,000 | 8 h 01 min | 2.8 GB |
| vqc_lin | top 8 | 5,000 | 9 h 27 min | 2.8 GB |
| vqc_noent | top 8 | 5,000 | 8 h 06 min | 2.7 GB |
| mlp_p64 | top 8 | 5,000 | 5 min | 1.9 GB |
| mlp_p120 | top 8 | 5,000 | 4 min | 2.0 GB |
| mlp_p128 | top 8 | 5,000 | 5 min | 2.4 GB |
| mlp_p256 | top 8 | 5,000 | 5 min | 2.8 GB |
| mlp_p512 | top 8 | 5,000 | 5 min | 2.2 GB |
| mlp_p1000 | top 8 | 5,000 | 6 min | 2.3 GB |
| mlp_p3000 | top 8 | 5,000 | 8 min | 2.6 GB |
| rff | top 8 | 5,000 | 10 min | 2.9 GB |
| logistic regression | top 8 | 5,000 / 50,000 | 7 min / 28 min | 1.7 / 1.8 GB |
| logistic regression | all 35 | 5,000 / 50,000 | 15 min / 1 h 08 min | 2.1 / 2.1 GB |
| mlp_large | top 8 | 5,000 / 50,000 | 1 h 31 min / 5 h 59 min | 2.1 / 2.2 GB |
| mlp_large | all 35 | 5,000 / 50,000 | 1 h 00 min / 4 h 25 min | 2.1 / 2.2 GB |
| XGBoost | top 8 / all 35 | 5,000 | 1 h 59 min / 2 h 16 min | 2.0 / 2.0 GB |
| Random Forest | top 8 / all 35 | 5,000 | 46 min / 45 min | 4.8 / 4.2 GB |

**Memory is not a problem.** No run used more than 4.8 GB of the 8 GB it asked for.

**The VQCs are the slow part: about 8–9.5 hours each, against minutes for the small classical models.** Where
the time goes in one VQC run (vqc; the other two are similar):

| Step | Time |
|---|---|
| Training the 12 trials | 5.1 h (14–38 min per trial; vqc_lin 15–51 min, vqc_noent 10–66 min) |
| Scoring all 12 trials on the whole validation block (9.35 million rows) | 2.3 h |
| Scoring the chosen model on the test block, exact | 13 min |
| The same, with 1,024 shots (E5) | 21 min |

Scoring the 12 trials on the full validation block is about 28% of a VQC run. It is pure computation on rows
already chosen by the protocol, so making it faster changes no result (measured on branch
`exp/val-scoring-batch`, section 5). A VQC run that reuses a tuned setting (seeds 1 and 2, protocol B, side checks)
trains once and should take about 1.25 h.

## 3. Learning rates at the edge of the range

For every model with a learning rate (or, for logistic regression, the regularisation strength C), the 12
values tried, sorted, with the validation 8-class macro-F1 of each; `*` marks the chosen trial. Flagged:
the chosen value is the lowest or second-lowest (rank 1–2) or the highest or second-highest (rank 11–12)
of the 12 values tried.

| Model | Search range | Chosen value | Rank of 12 | Flag |
|---|---|---|---|---|
| vqc | lr 0.001–0.1 | 0.0082 | 3 | |
| vqc_lin | lr 0.001–0.1 | 0.0114 | 8 | |
| vqc_noent | lr 0.001–0.1 | 0.0982 | 12 | **yes** |
| mlp_p64 | lr 0.0001–0.03 | 0.0064 | 11 | **yes** |
| mlp_p120 | lr 0.0001–0.03 | 0.0023 | 4 | |
| mlp_p128 | lr 0.0001–0.03 | 0.00094 | 5 | |
| mlp_p256 | lr 0.0001–0.03 | 0.0147 | 11 | **yes** |
| mlp_p512 | lr 0.0001–0.03 | 0.0027 | 7 | |
| mlp_p1000 | lr 0.0001–0.03 | 0.0017 | 6 | |
| mlp_p3000 | lr 0.0001–0.03 | 0.0017 | 7 | |
| rff | lr 0.0001–0.03 | 0.0133 | 11 | **yes** |
| mlp_large, top 8, 5,000 | lr 0.0001–0.03 | 0.00015 | 1 | **yes** |
| mlp_large, top 8, 50,000 | lr 0.0001–0.03 | 0.00027 | 2 | **yes** |
| mlp_large, all 35, 5,000 | lr 0.0001–0.03 | 0.0142 | 12 | **yes** |
| mlp_large, all 35, 50,000 | lr 0.0001–0.03 | 0.00015 | 1 | **yes** |
| logistic regression, top 8, 5,000 | C 0.0001–100 | 82.4 | 12 | **yes** |
| logistic regression, top 8, 50,000 | C 0.0001–100 | 23.6 | 11 | **yes** |
| logistic regression, all 35, 5,000 / 50,000 | C 0.0001–100 | 0.21 | 5 | |
| XGBoost, top 8 / all 35, 5,000 | learning rate 0.03–0.3 | 0.087 / 0.069 | 7 / 6 | |

Random Forest has no learning rate (it tunes depth, features per split and leaf size).

**What the flags mean.** A flag says the best value was near the end of the 12 values tried. It is a
problem only if the scores keep improving towards the end of the range, because then a value outside the
range might have been better. The validation scores show no such trend in any flagged model:

- **vqc_noent** chose 0.0982, at the very top of the range. The three highest values scored 0.434, 0.461 and
  0.464, and a value 20 times smaller (0.0042) scored 0.458. The curve is flat over the whole range; the top
  value won by 0.003, which is below the tuning noise level (section 4).
- **Logistic regression (top 8)** chose C = 82.4 and C = 23.6, but every C from 3.3 upwards scores within
  0.005 (0.437–0.442 at 5,000 rows, 0.446–0.447 at 50,000). The score has levelled off, so a larger C would
  not help.
- **mlp_large** chose the lowest value in three settings and the highest in one. Its scores jump up and down
  by 0.02–0.05 between neighbouring values with no direction, so the edge choices look like noise. The largest
  value tried (0.0142) is also well inside the range (top 0.03): 12 random draws did not reach the top.
- **mlp_p256 and rff** chose the second-highest value, which is well inside the range (0.0147 and 0.0133, top
  0.03); the highest value tried scored lower in both (0.478 and 0.457), so the best is inside the range.
- **mlp_p64** chose 0.0064 (second-highest); 0.021 scored lower (0.458 vs 0.466), so its best is inside the
  range too. One thing to note: every value below 0.002 scored about 0.33, and only the four values from 0.003
  upwards trained properly (0.43–0.47). So only 4 of its 12 trials were useful on this fold.

**Conclusion: on this fold and the stand-in inputs, no search range needs to move.** This rests on one fold,
one seed and stand-in inputs; the check is repeated on the DATA-6 runs of all five folds, before the ranges
are used for protocol B.

## 4. mlp_p120 and mlp_p128: same network, different scores

The pre-registered size ladder has `mlp_p120` (the match for `vqc_lin` and `vqc_noent`, 120 parameters) and
`mlp_p128` (a ladder rung). For 8 inputs and 8 classes, both targets give the same network: one hidden layer
of 7 units, 127 parameters (`"hidden": 7, "n_params": 127` in both result files). Yet their test 8-class
macro-F1 differs: 0.473 for mlp_p120 and 0.467 for mlp_p128.

**Cause: each model name has its own tuning file, drawn with its own random seed, so the two tried different
learning rates and picked different ones.** Training itself is deterministic.

| | Tuning seed | Learning rates tried | Chosen trial | Learning rate, weight decay | Test 8-class macro-F1 |
|---|---|---|---|---|---|
| mlp_p120 | 1820569673 | 0.00026–0.026 | 3 | 0.00226, 1e-5 | 0.4729 |
| mlp_p128 | 1649948795 | 0.00014–0.0088 | 4 | 0.00094, 1e-4 | 0.4670 |

**Evidence that training is deterministic.** mlp_p120 was run a second time (job 495) into a separate folder
(`results/e0_standin/repro_check/`, so nothing was overwritten). Everything matched the first run exactly:
the training history of all 12 trials (loss and validation score at every epoch), the chosen trial, the
thresholds, every test score (8-class macro-F1 0.47290337365020374 both times), and the saved model weights,
byte for byte (`cmp`). Same commit, same machine.

**Decision (Nouran, 2 Dec):** keep both rungs, as pre-registered. The gap between them, **0.006 test
8-class macro-F1** (0.008 on validation), is what tuning with a different set of 12 trials does to the same
network. It is reported as the **tuning noise level**: a difference between two models smaller than this
cannot be told apart from the luck of the tuning draw.

## 5. Notes for the full grid

- **Job 473 (XGBoost and Random Forest at N = 50,000)** was held for hours by the account's 64 GB group
  memory limit: job 360 holds 32 GB, and each of these runs asked for 48 GB. The request was lowered to 24 GB
  for the first run and 16 GB for the other three (decision Nouran, 2 Dec), so they fit beside job 360.
  Outcome (`sacct -j 473`, peak memory is `MaxRSS`):

  | Run | Model | State | Run time | Peak memory / requested |
  |---|---|---|---|---|
  | 473_0 | XGBoost, top 8 | completed | 1 h 56 min | 3.0 GB / 24 GB |
  | 473_1 | XGBoost, all 35 | completed | 1 h 34 min | 2.3 GB / 16 GB |
  | 473_2 | Random Forest, top 8 | **out of memory** after trial 9 of 12 | 1 h 03 min | 15.4 GB / 16 GB |
  | 473_3 | Random Forest, all 35 | completed | 1 h 37 min | 15.6 GiB / 16 GB |

  473_2 is not re-run (decision Nouran, 3 Dec): it is a stand-in run and the real grid replaces it.
  **Lesson for the real grid (decision Nouran, 3 Dec): Random Forest at N = 50,000 gets 32 GB per run,
  XGBoost at N = 50,000 gets 16 GB.**
  Learning rate, XGBoost at N = 50,000: all 35 chose the highest of the 12 values (0.280), top 8 the lowest
  (0.031), but neither curve rises towards the edge: all 35 scores 0.587 at the top against 0.583 at 0.057
  and 0.087 (gap 0.004, below the tuning noise level); top 8 scores 0.571–0.581 at every value. No range
  needs to move.
- **Throughput (decision Nouran, 2 Dec): run 8 at a time once job 360 is finished** (it finished on 2 Dec,
  21:13). No change to the pre-registration. Estimated time for the full grid (re-estimated 3 Dec from all 26
  fold-0 run times; 765 runs, about 490 run-hours): about 3–4 days of uninterrupted computing with the whole
  account (16 threads, 64 GB, the memory above for the N = 50,000 tree runs), up to about 6 days if other jobs
  use half of it, plus the time between stages. The earlier 2.4 days was too low.
- **Faster validation scoring: a smaller scoring batch, not a larger one** (measured 2 Dec, Slurm jobs 615 and
  619, script `experiments/bench_val_scoring.py` on branch `exp/val-scoring-batch`; the runner on `main` is
  unchanged). The finished `vqc` model scored 1,000,000 validation rows spread over the fold-0 block:

  | Scoring batch | 256 | 512 | 1,024 | 2,048 | 4,096 | **8,192 (today)** | 32,768 | 131,072 |
  |---|---|---|---|---|---|---|---|---|
  | Seconds, 1 thread | 52.5 | 51.5 | 49.6–53.3 | 66.3 | 68.8 | **79.5–80.2** | 136.8 | 173.8 |

  Every batch size gave identical probabilities (largest difference 0.0), so identical scores. Batches of
  256–1,024 are about 35% faster than today's 8,192; larger batches are slower. A second thread adds little
  (47.7 s at 1,024). For one VQC tuning run, scoring the 12 trials on validation would drop from about 2.3 h
  to about 1.5 h. Only the `vqc` model was measured. Changing the runner's scoring batch is a code change
  for a PR; it changes no result.
- **Memory request:** runs in job 472 used at most 4.8 GB, so 8 GB per run is enough for every model except
  the N = 50,000 tree runs (32 GB for Random Forest, 16 GB for XGBoost; see job 473 above).
