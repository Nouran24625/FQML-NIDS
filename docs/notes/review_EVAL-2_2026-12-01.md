# Review of EVAL-2 (`eval/stats`, Sheghaf): Nouran, 1 Dec 2026

Branch `origin/eval/stats` at f25a2c1 (`fqml/eval/stats.py`, `tests/test_stats.py`, `train_pool_rows` in the run
log). Read against `docs/specs/EVAL-2_stats.md` and PREREG_E0 §3–4. **Tests run:** `pytest tests/test_stats.py`,
16 passed (pandas 3.0, scipy 1.18, scikit-learn 1.9). There is no PR yet. Please open one against `main` and name
Nouran as reviewer.

## Verdict
The code is careful and faithful to the spec. **One change is needed before merging, and the error was in the
spec, not in the code:** the default `n_train` must be the training block. Sheghaf had already spotted the
issue in the `e0_primary` docstring ("r is about 62") and added the `n_train="block"` option. That made this easy
to find.

## 1. Must change: `n_train` in the correction (spec error, fixed 1 Dec)
The spec said n_train is the **training sample** (~150,000 rows at N = 5,000 per type). The test block has
~9.35 M rows, so r = n_test / n_train ≈ 62. The standard error then becomes √(0.2 + 62) ≈ 7.9 × sd(d), compared
with ≈ 0.73 × sd(d) when the training block is used (r ≈ 1/3).

What this does to E0, with five folds:

| r | mean(d) needed to win the strongest comparison (Holm, 0.05/6) | to pass at 0.05 |
|---|---|---|
| 0 (plain paired t-test) | 2.2 × sd(d) | 1.2 × sd(d) |
| **1/3 (training block)** | **3.5 × sd(d)** | **2.0 × sd(d)** |
| 62 (training sample) | 38 × sd(d) | 22 × sd(d) |

Example: if the VQC is ahead of `mlp_p64` by 0.020 on every fold (sd 0.004), the block version gives p = 0.002,
a win. The sample version gives p = 0.54, "no detectable difference". With the sample version, E0 could never
report a win or a loss, so every outcome would read as the negative result. That would be a design flaw, not a
finding.

Why the training block is right: the correction (Nadeau and Bengio, 2003) exists because different folds train
on overlapping data, which makes their scores correlated. It approximates that correlation as
n_test / (n_test + n_train). How much the folds overlap is set by how the data are split into blocks (each fold
trains on 3 of the 5 blocks), not by how many rows are then sampled from those blocks. For ordinary k-fold
cross-validation the same reasoning gives r = 1/(k − 1). With the sample counts, the implied correlation between
folds is 0.98, which would mean the folds are almost the same experiment. That is not true here.

**Done (Nouran, own documents, before any E0 result):** EVAL-2 spec §2 says training block, and spec test 7 is
added. PREREG_E0 §3 rule 2 now says "test-block and training-block row counts", with a §7 row dated 1 Dec. Both
are on `docs/eval2-ntrain` and go to the 3 Dec sync as a clarification to approve.

**For Sheghaf:** the patch `eval2_ntrain_block.patch` (applies cleanly on f25a2c1; 17 tests pass) makes `"block"`
the default in `fold_counts`, `e0_primary` and the command line, keeps `"sample"` for comparison only, updates
`test_e0_primary`, and adds `test_sample_counts_could_never_decide`. Apply it with `git apply` on `eval/stats`, or
make the same change yourself.

## 2. Checked and correct
- `paired_test`: d over the five common folds, sd with ddof 1, se = √((1/K + r)·sd²), df = 4, two-sided p; 95%
  and 99.17% (Bonferroni) intervals; the sd = 0 edge case is handled. Matches spec tests 1 and 2.
- `holm`: step-down with running max, capped at 1, stable ordering on ties, rejects on adjusted p < 0.05.
- `outcome`: wins / wins (negligible) below 0.01 / loses / no detectable difference (PREREG §3 rule 4).
- `fold_scores`: mean over seeds per fold; refuses duplicates, mixed variants, missing folds or seeds (names the
  run IDs), and NaN metrics. Good.
- `classical_equivalent_size`: isotonic fit on log(parameters), first rung that reaches the score, linear
  interpolation in log(parameters), "< min" and "> max" labels. Matches spec test 5 (128, √(128·256) ≈ 181).
- `e0_sizes` uses the **actual** parameter counts from the log. This matters, see 3.

## 3. Notes for the E0 report (no code change)
- **Actual sizes:** with 8 inputs and 8 classes, a one-hidden-layer MLP has 17h + 8 parameters. So `mlp_p64` has
  **59** parameters (vqc: 64), and `mlp_p120` and `mlp_p128` are the **same network** (h = 7, **127** parameters;
  vqc_lin and vqc_noent: 120). The report names the actual counts. "Same size" in comparisons 1–2 means "nearest
  reachable size" (59 is closer to 64 than 76 is). The ladder has six distinct points, and `e0_sizes` averages the
  two identical rungs and says so in `note`. Since both are trained with the same seeds, the 15 `mlp_p128` runs
  repeat `mlp_p120`'s work. They are cheap, so we leave the run list as pre-registered.
- **Protocol C:** `e0_primary(log, "C")` works once the runner writes protocol C rows. That depends on D16 and
  DATA-8a.

## 4. Next
Sheghaf: apply the patch (or the same change), open the PR, and name Nouran as reviewer. Nouran approves once the
default is `"block"`.
