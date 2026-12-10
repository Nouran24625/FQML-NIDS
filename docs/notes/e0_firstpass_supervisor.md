# E0 first pass, fold 0 (stand-in inputs): does the experiment pipeline run?

**FQML-NIDS · 2 Dec 2026 · Nouran, Ganna, Kareem, Sheghaf**

> **First pass on preliminary features, not final results.** These runs check that the experiment pipeline works
> (no crashes, run time, memory). They use preliminary stand-in inputs, so no detection score is shown or
> claimed. Scores come from the real preprocessing (DATA-6), which starts this week.

**What E0 is.** E0 compares small quantum-circuit classifiers (simulated on ordinary CPUs) with classical
models of the same size and with standard intrusion-detection models, on CICIoT2023 network-flow records. Each
model sorts traffic into 8 classes: benign plus 7 attack families (DDoS, DoS, Recon, Web, Brute force,
Spoofing, Mirai).

**What was run.** 23 training runs on one of the five data splits (fold 0), with one random seed. Each run tried
its own 12 pre-registered settings, kept the best one on a separate validation set, and scored a held-out
test set of 9.4 million records once. Training used 5,000 or 50,000 records per attack type.

| # | Model | Name | Size (parameters) | Input features | Training rows per type | Run time | Status |
|---|---|---|---|---|---|---|---|
| 1 | Quantum circuit (simulated) | `vqc` | 64 | top 8 | 5,000 | 8 h 01 min | done |
| 2 | Quantum circuit, linear read-out | `vqc_lin` | 120 | top 8 | 5,000 | 9 h 26 min | done |
| 3 | Quantum circuit, no entangling gates | `vqc_noent` | 120 | top 8 | 5,000 | 8 h 05 min | done |
| 4 | Small neural network | `mlp_p64` | 59 | top 8 | 5,000 | 5 min | done |
| 5 | Small neural network | `mlp_p120` | 127 | top 8 | 5,000 | 4 min | done |
| 6 | Small neural network | `mlp_p128` | 127 | top 8 | 5,000 | 5 min | done |
| 7 | Small neural network | `mlp_p256` | 263 | top 8 | 5,000 | 5 min | done |
| 8 | Small neural network | `mlp_p512` | 518 | top 8 | 5,000 | 5 min | done |
| 9 | Small neural network | `mlp_p1000` | 994 | top 8 | 5,000 | 6 min | done |
| 10 | Small neural network | `mlp_p3000` | 3,000 | top 8 | 5,000 | 8 min | done |
| 11 | Random-feature model | `rff` | 4,104 | top 8 | 5,000 | 10 min | done |
| 12 | Large neural network | `mlp_large` | 70,152 | top 8 | 5,000 | 1 h 31 min | done |
| 13 | Large neural network | `mlp_large` | 70,152 | top 8 | 50,000 | 5 h 59 min | done |
| 14 | Large neural network | `mlp_large` | 77,064 | all 35 | 5,000 | 59 min | done |
| 15 | Large neural network | `mlp_large` | 77,064 | all 35 | 50,000 | 4 h 25 min | done |
| 16 | Logistic regression | `lr` | 72 | top 8 | 5,000 | 7 min | done |
| 17 | Logistic regression | `lr` | 72 | top 8 | 50,000 | 28 min | done |
| 18 | Logistic regression | `lr` | 288 | all 35 | 5,000 | 15 min | done |
| 19 | Logistic regression | `lr` | 288 | all 35 | 50,000 | 1 h 08 min | done |
| 20 | XGBoost (boosted trees) | `xgb` | 836 trees, depth 4 | top 8 | 5,000 | 1 h 59 min | done |
| 21 | XGBoost (boosted trees) | `xgb` | 841 trees, depth 4 | all 35 | 5,000 | 2 h 16 min | done |
| 22 | Random Forest | `rf` | 300 trees, depth 16 | top 8 | 5,000 | 46 min | done |
| 23 | Random Forest | `rf` | 300 trees, depth 32 | all 35 | 5,000 | 45 min | done |

Run time is for the whole run: 12 settings trained, the best one chosen, and the test set scored. Four more runs
use XGBoost and Random Forest at 50,000 rows per type: both XGBoost runs and the Random Forest run on all 35
features are done. The Random Forest run on the top 8 features ran out of memory; it is not re-run, because
the real runs replace these preliminary ones, and the real runs give these models more memory.

**What it shows**

- **The pipeline works end to end.** All 23 runs finished without errors and wrote complete result files.
- **Results can be reproduced exactly.** One run was repeated from scratch and gave identical results, down to
  the saved model weights.
- **Memory.** The 23 runs used at most 4.8 GB. The Random Forest runs at 50,000 rows per type need about 16 GB
  or more (one ran out of memory at 16 GB), so the real runs give them 32 GB and the XGBoost runs at that size
  16 GB.
- **The simulated quantum circuits are the slow part:** 8–9.5 hours per run, against minutes for classical
  models of the same size. This is the cost of simulating the circuits on a CPU. The full experiment is 765
  runs, about 490 hours of computing in total. Taking into account the account's limits (16 processor threads,
  64 GB of memory, with the largest Random Forest runs needing 16–32 GB each), it should take about 3–4 days
  of uninterrupted computing on the university workstation. It could take up to about 6 days if other team jobs
  use half of the shared account. Time between stages, when the next batch is queued by hand, comes on top.
- **The pre-registered tuning ranges hold on this check.** No model needed a setting outside the range it was
  allowed to try, so the plan needs no change now; the check is repeated on the real runs.

**Next.** Once the real preprocessing (DATA-6) is in, the same pipeline runs all five data splits and three
seeds; the first detection scores come from those runs.
