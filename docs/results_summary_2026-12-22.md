# FQML-NIDS results summary, 22 Dec 2026

Read-only collection of the finished result files on the workstation. Nothing was re-run, moved or edited.

**How to read the tables.** Scores are test-block scores. Seeds are averaged within a fold first; mean ± standard deviation is then over the 5 folds (sample sd, n − 1). "Recall at 1% threshold" is the share of attack rows caught at the threshold set for 1% false alarms on benign validation rows; "false-alarm rate reached" is what that same threshold gives on the test block's benign rows. PRIV-4 has one fold only, so its spread is over 5 seeds.

## 1. Runs against the plan

| Part | Planned | Finished | Missing | Failed (no result) | Code commit in the result files | Results folder |
|---|---|---|---|---|---|---|
| E0 protocol A | 435 | 435 | 0 | 0 | 903cc56 (27), acf7673 (408) | `~/FQML-NIDS-grid/results/e0/runs` |
| E0 protocol B | 90 | 90 | 0 | 0 | acf7673 (90) | `~/FQML-NIDS-grid/results/e0/runs` |
| Protocol B sensitivity check (no `Tot sum`/`Rate`) | 90 | 90 | 0 | 0 | fc96366 (90) | `~/FQML-NIDS-sens/results/e0/runs` |
| PRIV-4 | 220 | 220 | 0 | 0 | b34ab88 (220) | `~/FQML-NIDS-priv/results/priv4_preliminary/runs` (also on `main`, #69) |
| E0 protocol C | 90 | 90 | 0 | 0 | 566e691 (90) | `~/FQML-NIDS-c/results/e0/runs` |

**No run is missing and none lacks a result.** Every file has the expected run ID, no row limit and a clean git tree; status is `done`, or `preliminary` for PRIV-4, which is what its plan prescribes.

Per model:

- **A (435):** 27 settings × 15 runs = 405 (`vqc`, `vqc_lin`, `vqc_noent`, `rff`, 7 MLP sizes; `lr`, `mlp_large`, `xgb`, `rf` with top 8 or all features at N = 5,000 or 50,000), plus 6 side checks × 5 runs (seed 0) = 30. All complete.
- **B, sensitivity check, C (90 each):** 6 core models × 15 runs. All complete.
- **PRIV-4 (220):** 11 models × 4 values of ε × 5 seeds = 20 per model. All complete.

**Slurm tasks that failed on the way, all re-run successfully:** the 4–6 Dec power loss and Slurm restart ended 162 E0 tasks (154 failed, 8 timed out) and 194 PRIV-4 tasks; the 11 Dec container outage ended 14 Random Forest tasks. Failed set-up attempts (protocol B cache warm-ups, sensitivity-check preparation, the first PRIV-4 launch) left no result files.

**Copies.** The 525 protocol A and B files in `~/FQML-NIDS-c/results/e0` and `~/FQML-NIDS-sens/results/e0_grid` are hard links to the grid clone's files, so they are counted once. Stand-in and preliminary E0 results in other clones are not used here.

**Commit note.** The 27 protocol A fold 0, seed 0 runs (jobs 639–641) record 903cc56, not acf7673; they were copied into the grid on 3 Dec.

## 2. Protocol A (primary)

`n50k` / `n20k`: 50,000 / 20,000 training rows per attack type instead of 5,000. `all`: all 35 features instead of the top 8.

| Model | Setting | Runs | 8-class macro-F1 | ROC-AUC | Recall at 1% threshold | False-alarm rate reached (%) |
|---|---|---|---|---|---|---|
| `vqc` | c8.top8 | 15/15 | 0.426 ± 0.009 | 0.987 ± 0.002 | 0.950 ± 0.024 | 0.91 ± 0.11 |
| `vqc_lin` | c8.top8 | 15/15 | 0.465 ± 0.028 | 0.993 ± 0.002 | 0.977 ± 0.002 | 1.05 ± 0.27 |
| `vqc_noent` | c8.top8 | 15/15 | 0.465 ± 0.034 | 0.993 ± 0.002 | 0.976 ± 0.004 | 1.06 ± 0.42 |
| `mlp_p64` | c8.top8 | 15/15 | 0.434 ± 0.030 | 0.992 ± 0.002 | 0.978 ± 0.001 | 1.02 ± 0.32 |
| `mlp_p120` | c8.top8 | 15/15 | 0.472 ± 0.026 | 0.993 ± 0.002 | 0.979 ± 0.001 | 1.15 ± 0.30 |
| `rff` | c8.top8 | 15/15 | 0.495 ± 0.023 | 0.994 ± 0.001 | 0.976 ± 0.004 | 1.01 ± 0.30 |
| `mlp_p128` | c8.top8 | 15/15 | 0.460 ± 0.031 | 0.993 ± 0.002 | 0.978 ± 0.002 | 1.09 ± 0.44 |
| `mlp_p256` | c8.top8 | 15/15 | 0.485 ± 0.023 | 0.994 ± 0.001 | 0.980 ± 0.001 | 0.97 ± 0.19 |
| `mlp_p512` | c8.top8 | 15/15 | 0.496 ± 0.022 | 0.994 ± 0.001 | 0.980 ± 0.001 | 1.12 ± 0.27 |
| `mlp_p1000` | c8.top8 | 15/15 | 0.506 ± 0.019 | 0.994 ± 0.001 | 0.980 ± 0.001 | 1.04 ± 0.30 |
| `mlp_p3000` | c8.top8 | 15/15 | 0.517 ± 0.016 | 0.994 ± 0.001 | 0.980 ± 0.001 | 1.04 ± 0.31 |
| `lr` | c8.top8 | 15/15 | 0.436 ± 0.025 | 0.993 ± 0.002 | 0.978 ± 0.001 | 1.08 ± 0.36 |
| `lr` | c8.top8.n50k | 15/15 | 0.452 ± 0.028 | 0.993 ± 0.002 | 0.978 ± 0.001 | 1.07 ± 0.39 |
| `lr` | c8.all | 15/15 | 0.514 ± 0.023 | 0.994 ± 0.001 | 0.975 ± 0.008 | 1.10 ± 0.61 |
| `lr` | c8.all.n50k | 15/15 | 0.539 ± 0.031 | 0.995 ± 0.001 | 0.977 ± 0.003 | 1.07 ± 0.67 |
| `mlp_large` | c8.top8 | 15/15 | 0.520 ± 0.018 | 0.995 ± 0.001 | 0.981 ± 0.001 | 1.09 ± 0.39 |
| `mlp_large` | c8.top8.n50k | 15/15 | 0.550 ± 0.021 | 0.995 ± 0.001 | 0.981 ± 0.001 | 0.98 ± 0.28 |
| `mlp_large` | c8.all | 15/15 | 0.568 ± 0.034 | 0.996 ± 0.001 | 0.981 ± 0.004 | 1.03 ± 0.32 |
| `mlp_large` | c8.all.n50k | 15/15 | 0.606 ± 0.027 | 0.996 ± 0.001 | 0.982 ± 0.004 | 1.10 ± 0.45 |
| `xgb` | c8.top8 | 15/15 | 0.552 ± 0.026 | 0.996 ± 0.001 | 0.983 ± 0.002 | 1.10 ± 0.39 |
| `xgb` | c8.top8.n50k | 15/15 | 0.586 ± 0.027 | 0.996 ± 0.001 | 0.984 ± 0.002 | 1.07 ± 0.45 |
| `xgb` | c8.all | 15/15 | 0.591 ± 0.043 | 0.997 ± 0.001 | 0.985 ± 0.003 | 1.05 ± 0.40 |
| `xgb` | c8.all.n50k | 15/15 | 0.633 ± 0.053 | 0.997 ± 0.001 | 0.984 ± 0.006 | 1.11 ± 0.51 |
| `rf` | c8.top8 | 15/15 | 0.548 ± 0.024 | 0.996 ± 0.001 | 0.983 ± 0.002 | 1.06 ± 0.36 |
| `rf` | c8.top8.n50k | 15/15 | 0.586 ± 0.027 | 0.996 ± 0.001 | 0.984 ± 0.002 | 1.08 ± 0.52 |
| `rf` | c8.all | 15/15 | 0.597 ± 0.030 | 0.997 ± 0.001 | 0.979 ± 0.009 | 0.98 ± 0.49 |
| `rf` | c8.all.n50k | 15/15 | 0.635 ± 0.044 | 0.996 ± 0.003 | 0.974 ± 0.026 | 1.06 ± 0.58 |

Side checks (seed 0 only, so one run per fold):

| Model | Setting | Runs | 8-class macro-F1 | ROC-AUC | Recall at 1% threshold | False-alarm rate reached (%) |
|---|---|---|---|---|---|---|
| `vqc` | c8.top8.L2 | 5/5 | 0.386 ± 0.031 | 0.942 ± 0.058 | 0.626 ± 0.472 | 1.54 ± 1.34 |
| `vqc` | c8.top8.L4 | 5/5 | 0.429 ± 0.016 | 0.976 ± 0.031 | 0.795 ± 0.388 | 0.82 ± 0.23 |
| `vqc` | c8.top8.n20k | 5/5 | 0.423 ± 0.020 | 0.984 ± 0.008 | 0.931 ± 0.073 | 1.08 ± 0.15 |
| `mlp_p64` | c8.top8.n20k | 5/5 | 0.425 ± 0.042 | 0.991 ± 0.003 | 0.973 ± 0.011 | 1.15 ± 0.35 |
| `vqc` | c8.top8.shots1024 | 5/5 | 0.404 ± 0.026 | 0.986 ± 0.002 | 0.968 ± 0.006 | 0.92 ± 0.31 |
| `vqc_lin` | c8.top8.shots1024 | 5/5 | 0.454 ± 0.018 | 0.993 ± 0.002 | 0.976 ± 0.003 | 1.03 ± 0.33 |

## 3. Protocol B (unseen attack types)

| Model | Setting | Runs | 8-class macro-F1 | ROC-AUC | Recall at 1% threshold | False-alarm rate reached (%) |
|---|---|---|---|---|---|---|
| `vqc` | c8.top8 | 15/15 | 0.288 ± 0.065 | 0.938 ± 0.087 | 0.700 ± 0.397 | 1.06 ± 0.16 |
| `vqc_lin` | c8.top8 | 15/15 | 0.307 ± 0.082 | 0.982 ± 0.029 | 0.931 ± 0.112 | 1.12 ± 0.33 |
| `vqc_noent` | c8.top8 | 15/15 | 0.292 ± 0.056 | 0.994 ± 0.006 | 0.981 ± 0.014 | 1.07 ± 0.42 |
| `mlp_p64` | c8.top8 | 15/15 | 0.267 ± 0.085 | 0.993 ± 0.007 | 0.981 ± 0.016 | 0.94 ± 0.31 |
| `mlp_p120` | c8.top8 | 15/15 | 0.267 ± 0.092 | 0.994 ± 0.006 | 0.973 ± 0.033 | 0.88 ± 0.29 |
| `rff` | c8.top8 | 15/15 | 0.276 ± 0.104 | 0.987 ± 0.015 | 0.917 ± 0.080 | 1.05 ± 0.28 |

The large spread of `vqc` comes from two folds. Recall per run (seeds 0, 1, 2):

| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| `vqc` | 0.373, 0.564, 0.315 | 0.003, 0.003, 0.416 | 0.987, 0.973, 0.981 | 0.980, 0.974, 0.980 | 0.988, 0.981, 0.989 |
| `vqc_lin` | 0.788, 0.895, 0.509 | 0.974, 0.978, 0.933 | 0.988, 0.987, 0.986 | 0.975, 0.977, 0.984 | 0.992, 0.996, 0.998 |

## 4. Protocol B sensitivity check (top 8 re-chosen without `Tot sum` and `Rate`)

| Model | Setting | Runs | 8-class macro-F1 | ROC-AUC | Recall at 1% threshold | False-alarm rate reached (%) |
|---|---|---|---|---|---|---|
| `vqc` | c8.top8.noTotRate | 15/15 | 0.216 ± 0.090 | 0.881 ± 0.099 | 0.415 ± 0.380 | 0.94 ± 0.26 |
| `vqc_lin` | c8.top8.noTotRate | 15/15 | 0.274 ± 0.089 | 0.989 ± 0.008 | 0.925 ± 0.078 | 1.19 ± 0.60 |
| `vqc_noent` | c8.top8.noTotRate | 15/15 | 0.279 ± 0.071 | 0.991 ± 0.012 | 0.859 ± 0.280 | 1.11 ± 0.35 |
| `mlp_p64` | c8.top8.noTotRate | 15/15 | 0.235 ± 0.097 | 0.984 ± 0.022 | 0.891 ± 0.195 | 1.13 ± 0.49 |
| `mlp_p120` | c8.top8.noTotRate | 15/15 | 0.255 ± 0.077 | 0.991 ± 0.012 | 0.923 ± 0.135 | 1.08 ± 0.38 |
| `rff` | c8.top8.noTotRate | 15/15 | 0.272 ± 0.106 | 0.986 ± 0.021 | 0.841 ± 0.289 | 1.09 ± 0.32 |

## 5. Protocol C (trained on CICIoT2023, tested on CICIoMT2024)

| Model | Setting | Runs | 8-class macro-F1 | ROC-AUC | Recall at 1% threshold | False-alarm rate reached (%) |
|---|---|---|---|---|---|---|
| `vqc` | c8.top8 | 15/15 | 0.051 ± 0.039 | 0.720 ± 0.082 | 0.305 ± 0.175 | 12.98 ± 21.92 |
| `vqc_lin` | c8.top8 | 15/15 | 0.041 ± 0.015 | 0.670 ± 0.197 | 0.384 ± 0.266 | 10.84 ± 10.73 |
| `vqc_noent` | c8.top8 | 15/15 | 0.074 ± 0.027 | 0.811 ± 0.156 | 0.834 ± 0.088 | 39.77 ± 48.56 |
| `mlp_p64` | c8.top8 | 15/15 | 0.089 ± 0.041 | 0.840 ± 0.126 | 0.520 ± 0.101 | 9.30 ± 12.69 |
| `mlp_p120` | c8.top8 | 15/15 | 0.101 ± 0.051 | 0.832 ± 0.124 | 0.724 ± 0.159 | 29.36 ± 26.25 |
| `rff` | c8.top8 | 15/15 | 0.137 ± 0.034 | 0.529 ± 0.253 | 0.691 ± 0.187 | 52.74 ± 38.81 |

- **The 1% threshold does not carry over.** It reaches 9–53% false alarms on average on CICIoMT2024, so the recall column is not recall at 1% false alarms and must not be compared with protocol A or B. ROC-AUC needs no threshold.
- 8-class macro-F1 averages the five families both datasets share (Benign, DDoS, DoS, Recon, Spoofing).
- **Not cleared for the E0 report yet.** The amendment that includes C (PREREG_E0 §7, row of 19 Dec) was written after scoring began and needs the approval of all four; it also requires #101 to be merged by Wed 23 Dec, 12:00. #101 was still open when this was written.

## 6. PRIV-4 (DP-SGD, protocol A fold 0, 5 seeds)

Detection loss: mean detection over attack types at the 1% threshold, ε = ∞ minus ε, paired by seed; mean [95% interval over seeds]. Positive = detection lost.

| Model | Runs | Detection, ε = ∞ (± sd over seeds) | Lost, ε = 8 | Lost, ε = 4 | Lost, ε = 1 |
|---|---|---|---|---|---|
| `vqc` | 20/20 | 0.588 ± 0.026 | 0.009 [-0.028, 0.045] | 0.021 [-0.036, 0.078] | 0.034 [-0.011, 0.079] |
| `vqc_noent` | 20/20 | 0.622 ± 0.005 | 0.011 [-0.010, 0.032] | 0.029 [-0.010, 0.069] | 0.056 [0.014, 0.098] |
| `rff` | 20/20 | 0.630 ± 0.003 | 0.010 [-0.001, 0.020] | 0.012 [0.000, 0.024] | 0.014 [0.008, 0.019] |
| `logreg` | 20/20 | 0.625 ± 0.003 | 0.009 [0.004, 0.015] | 0.009 [0.005, 0.013] | 0.008 [-0.000, 0.016] |
| `mlp_p64` | 20/20 | 0.623 ± 0.015 | 0.023 [0.006, 0.040] | 0.015 [-0.002, 0.033] | 0.011 [-0.017, 0.038] |
| `mlp_p120` | 20/20 | 0.637 ± 0.006 | 0.021 [0.001, 0.041] | 0.008 [-0.008, 0.025] | 0.010 [-0.008, 0.028] |
| `mlp_p128` | 20/20 | 0.613 ± 0.010 | -0.008 [-0.031, 0.014] | -0.009 [-0.028, 0.009] | -0.016 [-0.032, 0.001] |
| `mlp_p256` | 20/20 | 0.650 ± 0.012 | 0.016 [0.001, 0.032] | 0.016 [-0.001, 0.034] | 0.037 [0.008, 0.067] |
| `mlp_p512` | 20/20 | 0.655 ± 0.009 | 0.015 [0.003, 0.028] | 0.021 [0.005, 0.036] | 0.022 [0.012, 0.031] |
| `mlp_p1000` | 20/20 | 0.658 ± 0.006 | 0.023 [0.010, 0.037] | 0.027 [0.017, 0.036] | 0.027 [0.018, 0.036] |
| `mlp_p3000` | 20/20 | 0.662 ± 0.005 | 0.063 [0.018, 0.108] | 0.051 [0.028, 0.075] | 0.536 [0.182, 0.890] |

8-class macro-F1 lost, same layout:

| Model | Macro-F1, ε = ∞ (± sd over seeds) | Lost, ε = 8 | Lost, ε = 4 | Lost, ε = 1 |
|---|---|---|---|---|
| `vqc` | 0.400 ± 0.029 | 0.030 [-0.004, 0.063] | 0.023 [-0.022, 0.068] | 0.030 [-0.021, 0.081] |
| `vqc_noent` | 0.420 ± 0.010 | 0.016 [-0.017, 0.048] | 0.015 [-0.013, 0.043] | 0.055 [0.021, 0.090] |
| `rff` | 0.459 ± 0.004 | 0.027 [0.023, 0.031] | 0.027 [0.024, 0.031] | 0.032 [0.024, 0.040] |
| `logreg` | 0.406 ± 0.007 | 0.029 [0.023, 0.035] | 0.030 [0.024, 0.035] | 0.033 [0.017, 0.048] |
| `mlp_p64` | 0.388 ± 0.019 | 0.026 [-0.005, 0.057] | 0.014 [-0.013, 0.040] | 0.012 [-0.014, 0.038] |
| `mlp_p120` | 0.432 ± 0.015 | 0.038 [-0.018, 0.095] | 0.038 [0.001, 0.075] | 0.023 [-0.018, 0.065] |
| `mlp_p128` | 0.421 ± 0.015 | 0.033 [-0.023, 0.089] | 0.031 [-0.020, 0.082] | 0.032 [-0.007, 0.070] |
| `mlp_p256` | 0.462 ± 0.015 | 0.052 [0.028, 0.077] | 0.037 [-0.000, 0.074] | 0.062 [0.034, 0.090] |
| `mlp_p512` | 0.483 ± 0.020 | 0.038 [-0.000, 0.075] | 0.050 [0.012, 0.088] | 0.052 [0.012, 0.092] |
| `mlp_p1000` | 0.493 ± 0.011 | 0.053 [0.031, 0.075] | 0.049 [0.023, 0.074] | 0.076 [0.035, 0.117] |
| `mlp_p3000` | 0.488 ± 0.024 | 0.056 [0.014, 0.098] | 0.066 [0.024, 0.109] | 0.073 [0.028, 0.119] |

**`mlp_p3000` at ε = 1:** in 4 of 5 seeds the 1% threshold is exactly 1.0 (at least 1% of benign validation rows tie at the top score), and an alarm needs a score above the threshold, so nothing is detected. The 0.536 loss is mostly this tie: ROC-AUC is still 0.971.

The four metrics of the other tables, per ε (mean ± sd over seeds):

| Model | ε | 8-class macro-F1 | ROC-AUC | Recall at 1% threshold | False-alarm rate reached (%) |
|---|---|---|---|---|---|
| `vqc` | ∞ | 0.400 ± 0.029 | 0.989 ± 0.002 | 0.953 ± 0.049 | 1.01 ± 0.10 |
| `vqc` | 8 | 0.370 ± 0.013 | 0.988 ± 0.002 | 0.967 ± 0.010 | 0.97 ± 0.17 |
| `vqc` | 4 | 0.377 ± 0.019 | 0.988 ± 0.003 | 0.963 ± 0.011 | 1.05 ± 0.14 |
| `vqc` | 1 | 0.370 ± 0.024 | 0.986 ± 0.002 | 0.944 ± 0.048 | 0.96 ± 0.22 |
| `vqc_noent` | ∞ | 0.420 ± 0.010 | 0.992 ± 0.000 | 0.973 ± 0.003 | 1.03 ± 0.02 |
| `vqc_noent` | 8 | 0.404 ± 0.018 | 0.990 ± 0.001 | 0.967 ± 0.007 | 1.06 ± 0.06 |
| `vqc_noent` | 4 | 0.405 ± 0.015 | 0.988 ± 0.002 | 0.940 ± 0.055 | 1.06 ± 0.06 |
| `vqc_noent` | 1 | 0.364 ± 0.022 | 0.985 ± 0.003 | 0.885 ± 0.067 | 0.96 ± 0.14 |
| `rff` | ∞ | 0.459 ± 0.004 | 0.993 ± 0.000 | 0.970 ± 0.004 | 1.03 ± 0.19 |
| `rff` | 8 | 0.432 ± 0.001 | 0.992 ± 0.000 | 0.964 ± 0.004 | 1.11 ± 0.03 |
| `rff` | 4 | 0.432 ± 0.001 | 0.992 ± 0.000 | 0.963 ± 0.005 | 1.12 ± 0.02 |
| `rff` | 1 | 0.428 ± 0.004 | 0.991 ± 0.001 | 0.961 ± 0.006 | 0.99 ± 0.13 |
| `logreg` | ∞ | 0.406 ± 0.007 | 0.986 ± 0.001 | 0.977 ± 0.000 | 1.15 ± 0.01 |
| `logreg` | 8 | 0.377 ± 0.004 | 0.984 ± 0.000 | 0.977 ± 0.000 | 1.13 ± 0.02 |
| `logreg` | 4 | 0.376 ± 0.004 | 0.984 ± 0.000 | 0.977 ± 0.000 | 1.12 ± 0.01 |
| `logreg` | 1 | 0.374 ± 0.009 | 0.984 ± 0.001 | 0.977 ± 0.000 | 1.12 ± 0.02 |
| `mlp_p64` | ∞ | 0.388 ± 0.019 | 0.990 ± 0.001 | 0.977 ± 0.002 | 1.05 ± 0.04 |
| `mlp_p64` | 8 | 0.362 ± 0.016 | 0.989 ± 0.001 | 0.960 ± 0.020 | 0.97 ± 0.18 |
| `mlp_p64` | 4 | 0.375 ± 0.022 | 0.989 ± 0.001 | 0.970 ± 0.014 | 0.94 ± 0.21 |
| `mlp_p64` | 1 | 0.376 ± 0.016 | 0.988 ± 0.002 | 0.976 ± 0.002 | 0.98 ± 0.20 |
| `mlp_p120` | ∞ | 0.432 ± 0.015 | 0.992 ± 0.000 | 0.978 ± 0.001 | 1.08 ± 0.06 |
| `mlp_p120` | 8 | 0.394 ± 0.037 | 0.990 ± 0.001 | 0.977 ± 0.001 | 0.97 ± 0.17 |
| `mlp_p120` | 4 | 0.394 ± 0.022 | 0.991 ± 0.000 | 0.978 ± 0.002 | 1.01 ± 0.17 |
| `mlp_p120` | 1 | 0.409 ± 0.026 | 0.991 ± 0.001 | 0.973 ± 0.011 | 1.04 ± 0.05 |
| `mlp_p128` | ∞ | 0.421 ± 0.015 | 0.991 ± 0.000 | 0.977 ± 0.001 | 1.14 ± 0.05 |
| `mlp_p128` | 8 | 0.388 ± 0.034 | 0.990 ± 0.001 | 0.977 ± 0.001 | 0.93 ± 0.12 |
| `mlp_p128` | 4 | 0.390 ± 0.029 | 0.990 ± 0.001 | 0.977 ± 0.001 | 0.97 ± 0.09 |
| `mlp_p128` | 1 | 0.389 ± 0.021 | 0.990 ± 0.001 | 0.978 ± 0.001 | 0.95 ± 0.04 |
| `mlp_p256` | ∞ | 0.462 ± 0.015 | 0.993 ± 0.001 | 0.979 ± 0.002 | 1.13 ± 0.04 |
| `mlp_p256` | 8 | 0.410 ± 0.019 | 0.991 ± 0.002 | 0.979 ± 0.000 | 1.15 ± 0.02 |
| `mlp_p256` | 4 | 0.425 ± 0.024 | 0.991 ± 0.002 | 0.979 ± 0.000 | 1.15 ± 0.02 |
| `mlp_p256` | 1 | 0.400 ± 0.016 | 0.991 ± 0.001 | 0.977 ± 0.002 | 1.10 ± 0.08 |
| `mlp_p512` | ∞ | 0.483 ± 0.020 | 0.994 ± 0.000 | 0.979 ± 0.003 | 1.08 ± 0.16 |
| `mlp_p512` | 8 | 0.446 ± 0.019 | 0.992 ± 0.001 | 0.979 ± 0.000 | 1.06 ± 0.13 |
| `mlp_p512` | 4 | 0.434 ± 0.020 | 0.991 ± 0.003 | 0.979 ± 0.000 | 1.16 ± 0.02 |
| `mlp_p512` | 1 | 0.431 ± 0.022 | 0.989 ± 0.002 | 0.979 ± 0.000 | 1.14 ± 0.03 |
| `mlp_p1000` | ∞ | 0.493 ± 0.011 | 0.994 ± 0.000 | 0.981 ± 0.001 | 1.07 ± 0.19 |
| `mlp_p1000` | 8 | 0.440 ± 0.010 | 0.990 ± 0.002 | 0.978 ± 0.001 | 1.14 ± 0.05 |
| `mlp_p1000` | 4 | 0.445 ± 0.013 | 0.991 ± 0.002 | 0.976 ± 0.004 | 1.13 ± 0.06 |
| `mlp_p1000` | 1 | 0.417 ± 0.023 | 0.990 ± 0.002 | 0.979 ± 0.000 | 1.12 ± 0.01 |
| `mlp_p3000` | ∞ | 0.488 ± 0.024 | 0.994 ± 0.000 | 0.980 ± 0.003 | 1.10 ± 0.12 |
| `mlp_p3000` | 8 | 0.432 ± 0.019 | 0.988 ± 0.003 | 0.943 ± 0.045 | 1.08 ± 0.14 |
| `mlp_p3000` | 4 | 0.421 ± 0.015 | 0.986 ± 0.002 | 0.933 ± 0.056 | 1.16 ± 0.02 |
| `mlp_p3000` | 1 | 0.414 ± 0.026 | 0.971 ± 0.014 | 0.196 ± 0.437 | 0.20 ± 0.46 |

## 7. Slurm array 4003: re-scoring of the 30 `vqc` and `vqc_lin` protocol B models

All 30 tasks completed on 14 Dec (exit 0). Output: `~/FQML-NIDS-grid/results/rescore_b/`, logs `results/e0_logs/rescore_4003_*.log`.

- In all 30 runs the recomputed 1% threshold equals the one in the result file exactly.
- In all 30 runs the highest score is above the threshold, so the low recall in folds 0 and 1 is **not** caused by scores that cannot reach the threshold; most attack rows there score below it.
- The highest score on any test row belongs to an attack row (or ties with one) in every run. Scores are 32-bit, so 1.00000000 means 1 to that precision.

| Model | Fold | Seed | Highest attack score, any test row | Recomputed 1% threshold | Recall at that threshold | False-alarm rate reached (%) |
|---|---|---|---|---|---|---|
| `vqc` | 0 | 0 | 1.00000000 | 0.930813 | 0.373 | 1.08 |
| `vqc` | 0 | 1 | 0.99965596 | 0.961954 | 0.564 | 0.93 |
| `vqc` | 0 | 2 | 1.00000000 | 0.939420 | 0.315 | 1.07 |
| `vqc` | 1 | 0 | 0.99998420 | 0.981738 | 0.003 | 1.36 |
| `vqc` | 1 | 1 | 0.99999970 | 0.989524 | 0.003 | 1.15 |
| `vqc` | 1 | 2 | 0.99999166 | 0.952454 | 0.416 | 1.10 |
| `vqc` | 2 | 0 | 1.00000000 | 0.927889 | 0.987 | 1.17 |
| `vqc` | 2 | 1 | 1.00000000 | 0.913737 | 0.973 | 0.98 |
| `vqc` | 2 | 2 | 1.00000000 | 0.947528 | 0.981 | 0.71 |
| `vqc` | 3 | 0 | 1.00000000 | 0.931515 | 0.980 | 1.08 |
| `vqc` | 3 | 1 | 1.00000000 | 0.936148 | 0.974 | 1.48 |
| `vqc` | 3 | 2 | 1.00000000 | 0.928583 | 0.980 | 1.13 |
| `vqc` | 4 | 0 | 1.00000000 | 0.956807 | 0.988 | 0.87 |
| `vqc` | 4 | 1 | 1.00000000 | 0.985932 | 0.981 | 1.17 |
| `vqc` | 4 | 2 | 1.00000000 | 0.962558 | 0.989 | 0.57 |
| `vqc_lin` | 0 | 0 | 1.00000000 | 0.950470 | 0.788 | 1.01 |
| `vqc_lin` | 0 | 1 | 0.99999863 | 0.950568 | 0.895 | 0.96 |
| `vqc_lin` | 0 | 2 | 1.00000000 | 0.924897 | 0.509 | 0.98 |
| `vqc_lin` | 1 | 0 | 1.00000000 | 0.970270 | 0.974 | 1.55 |
| `vqc_lin` | 1 | 1 | 1.00000000 | 0.964756 | 0.978 | 1.80 |
| `vqc_lin` | 1 | 2 | 1.00000000 | 0.968889 | 0.933 | 1.31 |
| `vqc_lin` | 2 | 0 | 1.00000000 | 0.937054 | 0.988 | 1.12 |
| `vqc_lin` | 2 | 1 | 0.99999994 | 0.946721 | 0.987 | 1.50 |
| `vqc_lin` | 2 | 2 | 1.00000000 | 0.964177 | 0.986 | 0.67 |
| `vqc_lin` | 3 | 0 | 0.99999815 | 0.962035 | 0.975 | 1.28 |
| `vqc_lin` | 3 | 1 | 1.00000000 | 0.942720 | 0.977 | 1.33 |
| `vqc_lin` | 3 | 2 | 1.00000000 | 0.957925 | 0.984 | 1.33 |
| `vqc_lin` | 4 | 0 | 1.00000000 | 0.963677 | 0.992 | 0.76 |
| `vqc_lin` | 4 | 1 | 1.00000000 | 0.959758 | 0.996 | 0.45 |
| `vqc_lin` | 4 | 2 | 1.00000000 | 0.962507 | 0.998 | 0.80 |

(Recall and false-alarm rate are from the protocol B result files, not from array 4003.)

## 8. Where each number comes from

| Numbers | Source | Script and commit |
|---|---|---|
| Scores of every single run (A, B) | already there | `fqml/exp/e0.py` at acf7673 (27 runs: 903cc56) |
| Scores of every single run (sensitivity check) | already there | `fqml/exp/e0.py` at fc96366 |
| Scores of every single run (C) | already there | `fqml/exp/e0.py` at 566e691 (branch of #101, not on `main`) |
| Scores of every single run (PRIV-4) | already there | `experiments/priv4_pilot.py` at b34ab88 |
| A and B: mean ± sd of macro-F1, ROC-AUC, recall | already there (12 Dec, job 3583, `~/FQML-NIDS-sens/results/e0_tables/`); recomputed now, equal to the 5 decimals stored | `scripts/make_e0_tables.py`, run at fc96366 |
| A and B: false-alarm rate reached, mean ± sd | **computed now** (per run it was already in the results log) | script below |
| Sensitivity check: mean macro-F1 | already there (table 8, same job); recomputed now, equal | `scripts/make_e0_tables.py`, run at fc96366 |
| Sensitivity check: sd, ROC-AUC, recall, false-alarm rate | **computed now** | script below |
| C: every mean ± sd | **computed now**; agrees with the table posted on #101 on 19 Dec, whose script was not found | script below |
| PRIV-4: detection and macro-F1 lost, 95% intervals | already there (`summary.json`, 19 Dec) | `experiments/priv4_summary.py` at 89ed5ff |
| PRIV-4: sd over seeds, ROC-AUC, recall, false-alarm rate | **computed now** | script below |
| Array 4003: highest score, recomputed threshold | already there (14 Dec) | `results/rescore_b.py` in the grid clone: **never committed** (SHA-256 `842289f9ad59…`), run on the clone's code at acf7673 |
| Run counts | **computed now** | script below |

The script used now is not a file in the repository; it was run on 22 Dec and is copied here in full (Python standard library only, reads the result files, writes nothing). It enters the repository with the commit that adds this file.

<details><summary>Script</summary>

```python
"""Read-only: per-protocol counts and tables from the finished result files. Prints JSON."""
import json, hashlib, collections, statistics as st
from pathlib import Path
H = Path.home()
GRID, SENS, CC, PRIV = (H/p for p in ("FQML-NIDS-grid/results/e0/runs", "FQML-NIDS-sens/results/e0/runs",
    "FQML-NIDS-c/results/e0/runs", "FQML-NIDS-priv/results/priv4_preliminary/runs"))
CORE = ["vqc", "vqc_lin", "vqc_noent", "mlp_p64", "mlp_p120", "rff"]
LADDER = ["mlp_p128", "mlp_p256", "mlp_p512", "mlp_p1000", "mlp_p3000"]
planA = [(m, "c8.top8", k, s) for m in CORE + LADDER for k in range(5) for s in range(3)]
planA += [(m, v, k, s) for m in ("lr", "mlp_large", "xgb", "rf") for v in ("c8.top8", "c8.top8.n50k", "c8.all", "c8.all.n50k") for k in range(5) for s in range(3)]
planA += [(m, v, k, 0) for m, v in (("vqc", "c8.top8.L2"), ("vqc", "c8.top8.L4"), ("vqc", "c8.top8.n20k"), ("mlp_p64", "c8.top8.n20k"), ("vqc", "c8.top8.shots1024"), ("vqc_lin", "c8.top8.shots1024")) for k in range(5)]
core = lambda v: [(m, v, k, s) for m in CORE for k in range(5) for s in range(3)]
PLANS = {"A": (GRID, "E0-ciciot2023", "A", planA), "B": (GRID, "E0-ciciot2023", "B", core("c8.top8")),
         "sens": (SENS, "E0-ciciot2023", "B", core("c8.top8.noTotRate")), "C": (CC, "E0-ciciomt2024", "C", core("c8.top8")),
         "PRIV4": (PRIV, "PRIV4-ciciot2023", "A", [(m, f"c8.top8.eps{e}", 0, s) for m in ["vqc", "vqc_noent", "rff", "logreg", "mlp_p64", "mlp_p120"] + LADDER for e in ("inf", "8", "4", "1") for s in range(5)])}
MET = {"f1": lambda t: t["all"]["c8"]["macro_f1"], "auc": lambda t: t["all"]["binary"]["roc_auc"],
       "recall": lambda t: t["all"]["binary"]["fpr_1pct"]["attack_recall"], "fpr": lambda t: t["all"]["binary"]["fpr_1pct"]["fpr_reached"]}
out = {}
for name, (d, pre, prot, plan) in PLANS.items():
    want = {f"{pre}-{m}-{v}-{prot}-f{k}-s{s}": (m, v, k, s) for m, v, k, s in plan}
    assert len(want) == len(plan)
    bad, vals, commits, dirty, fin = [], collections.defaultdict(lambda: collections.defaultdict(dict)), collections.Counter(), 0, []
    for rid, (m, v, k, s) in want.items():
        p = d/f"{rid}.json"
        if not p.exists(): bad.append((rid, "missing")); continue
        r = json.loads(p.read_text())
        if r["status"] != ("preliminary" if name == "PRIV4" else "done") or r["run_id"] != rid or r.get("limits"): bad.append((rid, r["status"], r["run_id"], r.get("limits"))); continue
        g = r["environment"]["git"]; commits[g["commit"][:7]] += 1; dirty += bool(g["dirty"]); fin.append(r["finished"])
        for q, f in MET.items(): vals[(m, v)][q][(k, s)] = f(r["test"])
        if name == "PRIV4":
            vals[(m, v)]["det"][(k, s)] = r["primary"]["mean_detection_fpr_1pct"] if "mean_detection_fpr_1pct" in r["primary"] else None
            vals[(m, v)]["primary"] = list(r["primary"])
    extra = [f.name for f in d.glob(f"{pre}-*-{prot}-f*.json") if f.stem not in want]
    rows = {}
    for (m, v), q in vals.items():
        row = {"n": len(q["f1"])}
        for x in [*MET] + (["det"] if name == "PRIV4" else []):
            if name == "PRIV4": z = list(q[x].values())
            else: z = [st.mean(q[x][(k, s)] for s in range(5) if (k, s) in q[x]) for k in range(5) if any((k, s) in q[x] for s in range(5))]
            row[x] = (st.mean(z), st.stdev(z), min(z), max(z)); row[x+"_all"] = {f"f{k}s{s}": w for (k, s), w in q[x].items()}
        rows[f"{m}|{v}"] = row
    out[name] = dict(plan=len(plan), done=len(plan)-len(bad), bad=bad, extra=extra, commits=commits, dirty=dirty, first=min(fin), last=max(fin), rows=rows)
    if name == "PRIV4": out[name]["primary"] = q["primary"]
resc = []
for m in ("vqc", "vqc_lin"):
    for k in range(5):
        for s in range(3):
            r = json.loads((GRID.parent.parent/f"rescore_b/E0-ciciot2023-{m}-c8.top8-B-f{k}-s{s}.json").read_text())
            b = json.loads((GRID/f"{r['run_id']}.json").read_text())["test"]["all"]["binary"]["fpr_1pct"]
            resc.append(dict(m=m, k=k, s=s, **{x: r[x] for x in ("test_max", "test_max_attack_rows", "ceiling_from_weights", "val_benign_max", "test_rows")}, thr=r["thr_recomputed"]["fpr_1pct"], thr_file=r["thr_in_result"]["fpr_1pct"], recall=b["attack_recall"], fpr=b["fpr_reached"]))
out["rescore"] = resc
print(json.dumps(out))
```

</details>
