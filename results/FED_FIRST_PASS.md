# Federated work: first-pass results (Kareem, 24 Nov 2026; re-run without `Number` the same day; protocol B 25 Nov)

Protocol A fold 0, validation block, stand-in top-8 features (DATA-6 pending), thresholds for "caught at 1% false
alarms" set on the same block. These are pipeline checks and first evidence, **not reported results**: those need
DATA-6, EVAL-1, the runner's test-block thresholds and 5 folds x 3 seeds (`scripts/workstation/run_fed_grid.sh`).
Every batched-vs-sequential check passed (largest difference 2e-10).

**Features.** `Number` is the packet-window size, a recording setting that acted as a shortcut under protocol B
(`results/checkpoint1_no_number.json`; D9 addition, proposed 24 Nov). Every run below was repeated with `Number`
excluded (the default of the experiment scripts since 24 Nov, `--exclude IAT,Number`; files `*_xNumber.json`).
The stand-in top-8 changed from `... Tot size, Number` to `Header_Length, Rate, ack_flag_number, ack_count, Tot sum,
Max, AVG, Tot size`: `Rate` took `Number`'s place. Tables give the new value with the old one (with `Number`) in
brackets. Four of the eight inputs (`Tot sum`, `Max`, `AVG`, `Tot size`) are still near-copies of one signal;
DATA-6's redundancy rule (Spearman |rho| >= 0.95) removes that.

**Summary: every conclusion below survives without `Number`.** Macro-F1 moved by -0.06 to +0.07 per run, about as
much as changing the seed. The VQC lost the most (sites split, FedAvg 0.429 -> 0.368; centralised 0.435 -> 0.413).

## 0. Over 5 folds and 3 seeds (workstation, 25 Nov; `results/fedgrid_25nov/`)

The fold-0 findings below were re-run on all 5 folds (protocol A) and 3 seeds: 55 runs, `Number` excluded, stand-in
features, validation block. Summary script: `python -m experiments.fed_grid_summary`. Values are mean ± standard
deviation over runs; "in k/n" counts the runs where the difference exceeds 0.01 (macro-F1) or 0.02 (recall).

**Attacks** (FED-2, 3,000-parameter MLP, 20% malicious, 15 runs):

| Split | Web recall, no attack | Web recall under Web suppression: FedAvg / median / trimmed mean | Label flip, macro-F1 change: FedAvg / median / trimmed mean |
|---|---|---|---|
| IID | 0.51 ± 0.07 | **0.12 ± 0.06 / 0.39 ± 0.09 / 0.29 ± 0.11** (median better in 15/15, trimmed mean in 15/15) | −0.07 ± 0.03 / 0.00 ± 0.01 / −0.02 ± 0.02 |
| Sites | 0.44 ± 0.18 | 0.07 ± 0.08 / 0.10 ± 0.17 / 0.08 ± 0.11 (median better in 5/15, worse in 4/15) | −0.02 / −0.03 / −0.03 |
| Whole-family sites | 0.00 | 0.00 / 0.00 / 0.00 (Web is not learned on this split even without attack) | −0.03 / −0.08 / −0.10 |

**Cost of a robust aggregator with no attacker** (FED-6, macro-F1 against FedAvg, 15 runs per model):

| Split | 59-parameter MLP: median / trimmed mean | 3,000-parameter MLP: median / trimmed mean |
|---|---|---|
| IID | +0.01 / +0.01 (lower in 0/15) | 0.00 / 0.00 (lower in 0/15) |
| Dirichlet 0.5 | +0.02 / +0.02 (higher in 10/15) | +0.02 / +0.02 (higher in 9–10/15) |
| Sites | +0.01 / 0.00 (lower in 6/15, 3/15) | −0.01 / 0.00 (lower in 9/15, 7/15) |
| Whole-family sites | **−0.06 ± 0.10** / −0.01 (lower in **10/15**, 7/15) | **−0.03 ± 0.06** / −0.02 (lower in **11/15**, 8/15) |

**Federation against a site alone** (FED-4, protocol A, 5 folds, seed 0): right family for attack types a site never
held, FedAvg / local-only / centralised:
- 3,000-parameter MLP: 0.53 / 0.35 / 0.65 on sites, 0.38 / 0.00 / 0.61 on whole-family sites (FedAvg higher in 5/5 folds each).
- 59-parameter MLP: 0.51 / 0.33 / 0.62 on sites, 0.37 / 0.00 / 0.56 on whole-family sites (5/5 each).
- Detection of those types at 1% false alarms is the same federated or alone (0.55–0.63).

**Protocol B** (5 folds, seed 0), right family for types no site held, FedAvg / local-only:
- 3,000-parameter MLP: 0.45 ± 0.11 / 0.39 ± 0.06 on sites (FedAvg higher in 4/5 folds); 0.37 / 0.32 on whole-family
  sites (3/5).
- 59-parameter MLP: 0.43 / 0.37 on sites (3/5); 0.29 / 0.31 on whole-family sites (local higher in 4/5).
- Detection 0.57–0.65 in every setting, federated or not.

**What holds and what changes:**
1. **Holds, stronger:** robust aggregation stops Web suppression on IID sites in every run (median: 0.12 → 0.39) and
   fails on the sites split (no aggregator reliably better than FedAvg).
2. **Holds:** median costs detection with no attacker on whole-family sites (lower than FedAvg in 21 of 30 runs);
   no cost on IID sites (0 of 30).
3. **Holds, every fold:** under protocol A, federation names the family of types a site never held (5/5 folds,
   both model sizes); detection is the same either way.
4. **Weaker than fold 0 suggested:** under protocol B the family gain is small and not consistent (fold 0's 0.58 vs
   0.45 was a favourable fold); with the 59-parameter model it is absent.
5. **Reproducibility:** the same run (same seed) on the laptop and the workstation differs by up to 0.06 macro-F1
   for the 3,000-parameter MLP (0.002 for the 59-parameter one): floating-point differences between CPUs grow over
   100 rounds. Single runs are not claims; every reported number is a mean over seeds and folds.

## 0b. The VQC at learning rate 0.003, 5 folds × 3 seeds (workstation, 26–30 Nov; `results/fedgrid_25nov/fed4_vqc/`)

FED-4 with the 64-parameter VQC and the matched 59-parameter MLP, both at lr 0.003 (the best value of the probe in
section 1b, not yet the per-fold tuned value of D11 part 2), protocols A and B, 5 folds × 3 seeds (15 runs per
protocol), `Number` excluded, stand-in features, validation block. Summary: the last two blocks of
`python -m experiments.fed_grid_summary`. Mean ± standard deviation over runs; "in k/15" counts runs.

| Protocol | Split | Macro-F1, FedAvg: VQC / MLP | Caught at 1% FPR, FedAvg: VQC / MLP | Caught at 1% FPR, centralised: VQC / MLP | Right family of never-held types, VQC: FedAvg / local |
|---|---|---|---|---|---|
| A | IID | 0.40 / 0.43 | 0.60 / 0.66 (VQC lower in 15/15) | 0.59 / 0.66 | – |
| A | Sites | 0.35 / 0.33 | 0.59 / 0.66 (10/15) | 0.59 / 0.66 | **0.54 / 0.28** (15/15) |
| A | Whole-family sites | 0.31 / 0.29 | **0.52 ± 0.16 / 0.65 ± 0.01** (10/15) | 0.59 / 0.66 | **0.47 / 0.00** (15/15) |
| B | IID | 0.24 / 0.27 | 0.42 / 0.54 (13/15) | 0.42 ± 0.12 / 0.54 | 0.43 / 0.42 (types no site held; 3/15) |
| B | Sites | 0.24 / 0.22 | 0.44 / 0.53 (10/15) | 0.42 / 0.54 | 0.42 / 0.33 (13/15) |
| B | Whole-family sites | 0.24 / 0.23 | 0.40 / 0.53 (13/15) | 0.42 / 0.54 | 0.44 / 0.29 (14/15) |

1. **The collapse is gone at lr 0.003.** The centralised VQC under protocol B fold 0 caught 0.12 of attacks at 1%
   FPR at lr 0.01 and 0.40 at lr 0.003; over 15 runs, 0.42 ± 0.12. The learning rate was the cause, as the probe
   found.
2. **Macro-F1: the VQC equals the matched MLP** (within 0.04 in every setting; slightly higher on the non-IID
   splits, slightly lower on IID).
3. **Detection at 1% false alarms: the VQC is below the matched MLP** in every setting: centralised by 0.07 under
   protocol A and 0.12 under protocol B; FedAvg by 0.06–0.13.
4. **Federation helps the VQC name attack types a site never held, as it does the MLP** (protocol A: 15/15 runs on
   both non-IID splits; protocol B: 13/15 on sites, 14/15 on whole-family sites). On the sites split it also helps
   the VQC *detect* them (protocol A 0.56 against 0.37 alone; B 0.51 against 0.38), because a VQC trained alone
   detects them poorly; an MLP alone already detects them (0.58 and 0.60).
5. **FedAvg of the VQC is unstable on whole-family sites.** Under protocol A, 5 of 15 runs fall to 0.23–0.38
   caught at 1% FPR (three of them seed 0, which is why the seed-0 result in the first version of this section,
   0.38 ± 0.16, looked worse); the other 10 reach 0.53–0.67. The MLP is at 0.65 ± 0.01 in every run.
6. **Protocol B varies a lot between folds** (± 0.12–0.17 for the VQC): it depends on which types are held out.

These runs give no quantum advantage: the VQC is not better than a classical model of the same size on any measure
here, and worse on detection. Thresholds are set on the block they are applied to; reported numbers wait for
EXP-0 (validation thresholds applied to test), DATA-6 (its log rule on `Variance` added 0.03 in the probe) and the
tuned learning rate (D11 part 2).

## 0c. Attacks under protocol B, 5 folds and 3 seeds (workstation, 29 Nov; `results/fedgrid_25nov/fed2/attacks_B_*`)

FED-2 as in section 0 (3,000-parameter MLP, 20% malicious clients, lr 0.01, `Number` excluded, stand-in features,
validation block), under protocol B: 15 runs. Under protocol B the validation block holds the attack types no site
trained on, so **"Web recall" here is recall on a Web type never seen in training** (CommandInjection, SqlInjection,
XSS, Backdoor_Malware, BrowserHijacking + Uploading_Attack in folds 0–4). The suppression attack relabels the Web
types the sites *do* hold as Benign, and the question is whether that also hides the unseen one.

| Split | Unseen-Web recall, no attack | Under Web suppression: FedAvg / median / trimmed mean | Label flip, macro-F1 change: FedAvg / median / trimmed mean |
|---|---|---|---|
| IID | 0.56 ± 0.12 | **0.31 ± 0.18 / 0.49 ± 0.12 / 0.48 ± 0.14** (median better in 14/15, trimmed mean in 15/15) | −0.04 ± 0.03 / 0.00 / 0.00 |
| Sites | 0.51 ± 0.21 | 0.20 / 0.22 / 0.25 (median better in 6/15, worse in 4/15; trimmed mean 8/15 and 5/15) | 0.00 / +0.01 / 0.00 |
| Whole-family sites | 0.04 (Web is barely learned on this split) | 0.00 / 0.00 / 0.00 | −0.04 / −0.07 / −0.04 |

Mirai recall (the frequent control family) under Mirai suppression, FedAvg: 0.59 → 0.59 on IID sites, 0.59 → 0.52 on
sites, **0.59 → 0.26 on whole-family sites**; median and trimmed mean do not recover it there (0.36 and 0.26).

1. **The poisoning carries over to attack types no site trained on.** Suppressing the known Web types under FedAvg
   cuts recall on an unseen Web type from 0.56 to 0.31 (IID) and from 0.51 to 0.20 (sites): the model learns
   "Web-like traffic is benign", not only "these rows are benign".
2. **The protocol A pattern holds:** robust aggregation protects on IID sites in almost every run (median 14/15,
   trimmed mean 15/15) and fails on the sites split, where each site holds different attack types.
3. **A frequent family can also be hidden when only a few sites hold it** (Mirai on whole-family sites, where an
   attacker is one of its few holders: 0.59 → 0.26), and no robust rule restores it.

## 0d. The final runner, and an optimizer check (30 Nov; corrected 3 Dec; `experiments/fed_final.py`)

With EXP-0 on `main` (#55), the federated finals are scored as E0 runs are: EXP-0's rows and inputs, alarm
thresholds from the full validation block, the test block scored once with EVAL-1, E0 result files
(`results/fed_final_standin/` until DATA-6). The grid (`vqc` against `mlp_p64`, IID / sites / whole-family sites,
protocols A and B, 5 folds × 3 seeds) runs on the workstation.

Its first runs showed IID FedAvg well below centralised training (protocol A fold 0, `mlp_p64`, full test block,
8-class macro-F1: 0.31 against 0.46), where the earlier grid had them level (section 0). The check
(`python -m experiments.fed_adam_reset_check`, `results/fed4/adam_reset_check_A_f0.json`; same rows, 1,000
validation rows per type, lr 0.01, 100 rounds):

| Inputs | FedAvg | Centralised, one Adam for the run | Centralised, a fresh Adam every round |
|---|---|---|---|
| EXP-0 stand-in (log on heavy-tailed features) | 0.430 | **0.507** | 0.439 |
| First federated stand-in (section 0) | 0.448 | 0.439 | 0.442 |

**30 Nov reading (kept for the record, withdrawn below).** FedAvg starts a fresh Adam on each client every round
(D3), and centralised training with that schedule scored like FedAvg (0.439), so the gap was put down to the
optimizer. More rounds did not close it (FedAvg 0.40 at 300 rounds, 0.38 at 1,000). The runner got a fourth arm,
`central_reset` (pooled rows, FedAvg's optimizer schedule), to separate what resetting Adam costs
(central → central_reset) from what not pooling the rows costs (central_reset → fedavg).

**Correction (3 Dec): over the full stand-in grid there is no IID gap and no optimizer effect.** All arms on IID
sites, full test block, 8-class macro-F1, mean ± sd over folds and seeds, 15 runs per cell (180 runs of job 360 and 3
`central_reset` top-up runs of job 659;
`python -m experiments.fed_final_summary results/fed_final_standin`, its section 5; #64):

| Model | P | Centralised | Centralised, fresh Adam every round | FedAvg | FedAvg − centralised, paired: mean, range | Lower / higher by > 0.02 |
|---|---|---|---|---|---|---|
| `mlp_p64` | A | 0.348 ± 0.056 | 0.332 ± 0.044 | 0.342 ± 0.049 | −0.006, −0.15 to +0.09 | 5 / 5 of 15 |
| `mlp_p64` | B | 0.267 ± 0.095 | 0.271 ± 0.084 | 0.278 ± 0.093 | +0.011, −0.10 to +0.18 | 5 / 5 of 15 |
| `vqc` | A | 0.364 ± 0.020 | 0.361 ± 0.017 | 0.360 ± 0.014 | −0.004, −0.05 to +0.03 | 3 / 1 of 15 |
| `vqc` | B | 0.244 ± 0.082 | 0.268 ± 0.072 | 0.250 ± 0.092 | +0.006, −0.18 to +0.20 | 4 / 3 of 15 |

- The three arms are within 0.025 of each other in every row, and FedAvg is as often above centralised training
  as below it. Federation costs nothing on IID sites with these inputs, and there is no optimizer effect to report.
- The final runner reproduces the 30 Nov run (protocol A, fold 0, seed 0: centralised 0.46, FedAvg 0.31), but it
  is the largest FedAvg deficit of the 15 runs. One run says little here: the same arm moves by up to 0.27 between
  seeds of one fold (`mlp_p64`, protocol B, fold 0, centralised: 0.17 / 0.13 / 0.40). The 30 Nov check was also
  one run, on 1,000 validation rows per type. Only means over folds and seeds are claims.
- In that run itself (`mlp_p64`, protocol A, fold 0, seed 0, test block) the reset sits between the other two:
  centralised 0.461, `central_reset` 0.355, FedAvg 0.310. So on the test block it explains part of that run's gap,
  not all of it as on validation; over the grid there is no gap to explain.
- `central_reset` stays in the runner as a control. Three protocol A runs were missing from job 360 (`mlp_p64` fold
  0 seeds 0 and 1, `vqc` fold 0 seed 0); job 659 added them. It also re-ran `vqc` fold 0 seed 1, which existed as a
  file from before pooling: the same macro-F1 to the last digit (the summary's duplicate check), a reproducibility
  check of the runner.
- The 30 Nov open question (a server-side optimizer such as FedAdam to recover a lost 0.07) is dropped: there is
  nothing lost to recover.

## 0e. The federated finals on DATA-6 (11–16 Dec, summarised 22 Dec; `results/fed_final/summary/`)

The grid of section 0d on the real inputs: `vqc` against `mlp_p64`, IID / sites / whole-family sites, protocols A and B,
5 folds × 3 seeds (Slurm array 3230, 180 of 180 tasks, 480 result files). All files are from commit 070cc70 with a clean
checkout, on DATA-6 inputs, with learning rates from E0's tuning (per fold under protocol A, the majority choice under
protocol B). Thresholds come from the validation block, and the test block is scored once with EVAL-1. `summary.md` has
every table and `summary_runs.csv` one row per run. The result files themselves (172 MB) stay on the workstation.

**Attack types a site never held** (FedAvg against the site alone, paired; margin 0.02):

| Model | P | Split | Right family | Detected at 1% FPR |
|---|---|---|---|---|
| `mlp_p64` | A | sites | 0.530 vs 0.301 (15/15 higher) | 0.597 vs 0.557 (8 higher, 1 lower) |
| `mlp_p64` | A | whole-family | 0.391 vs 0.000 (15/15) | 0.556 vs 0.504 (10 higher, 0 lower) |
| `mlp_p64` | B | sites | 0.378 vs 0.330 (11 higher, 1 lower) | 0.581 vs 0.547 (10 higher, 0 lower) |
| `mlp_p64` | B | whole-family | 0.328 vs 0.270 (8 higher, 1 lower) | 0.557 vs 0.538 (12 higher, 2 lower) |
| `vqc` | A | sites | 0.559 vs 0.333 (15/15) | 0.501 vs 0.426 (12 higher, 1 lower) |
| `vqc` | A | whole-family | 0.324 vs 0.000 (15/15) | 0.281 vs 0.322 (7 higher, 7 lower) |
| `vqc` | B | sites | 0.391 vs 0.335 (6 higher, 5 lower) | 0.425 vs 0.401 (10 higher, 5 lower) |
| `vqc` | B | whole-family | 0.291 vs 0.266 (7 higher, 7 lower) | 0.212 vs 0.379 (2 higher, 12 lower) |

**Whole test block**, 8-class macro-F1 and attack recall at 1% FPR, mean ± sd:

| Model | P | Centralised | FedAvg, IID | FedAvg, sites | FedAvg, whole-family |
|---|---|---|---|---|---|
| `mlp_p64` | A | 0.397 ± 0.057; 0.974 ± 0.009 | 0.391 ± 0.054; 0.935 ± 0.142 | 0.358 ± 0.062; 0.936 ± 0.116 | 0.300 ± 0.052; 0.974 ± 0.009 |
| `mlp_p64` | B | 0.241 ± 0.067; 0.978 ± 0.014 | 0.230 ± 0.091; 0.941 ± 0.165 | 0.232 ± 0.101; 0.982 ± 0.014 | 0.230 ± 0.119; 0.895 ± 0.239 |
| `vqc` | A | 0.382 ± 0.025; 0.945 ± 0.089 | 0.401 ± 0.023; 0.965 ± 0.008 | 0.370 ± 0.044; 0.812 ± 0.240 | 0.252 ± 0.064; 0.443 ± 0.324 |
| `vqc` | B | 0.249 ± 0.084; 0.814 ± 0.300 | 0.243 ± 0.083; 0.750 ± 0.357 | 0.242 ± 0.104; 0.728 ± 0.353 | 0.198 ± 0.125; 0.264 ± 0.355 |

**What holds from the stand-in grid**
- Under protocol A, federation names the family of never-held types in 15/15 runs for both models and both non-IID
  splits. The gain in detecting them is much smaller.
- There is no IID gap: centralised, centralised with the reset and FedAvg are within 0.03 macro-F1 for both models and
  protocols. FedAvg minus centralised, paired, is −0.005 and −0.011 for `mlp_p64` (A, B), and +0.020 and −0.006 for `vqc`.
- The VQC under FedAvg on whole-family sites is unstable: recall at 1% FPR is below 0.5 in 9 of 15 runs under protocol
  A and 12 of 15 under B. For `mlp_p64` that is 0 and 1.

**What changed**
- **The VQC no longer names never-held types as well as the MLP on whole-family sites:** 0.32 against 0.39 (lower in 10
  of 15 runs), where the stand-in grid had 0.49 against 0.37. On the sites split it is slightly higher (+0.03, 11 of 15).
- On whole-family sites under FedAvg, the VQC's macro-F1 is lower than the MLP's by more than 0.01 in
  11 of 15 paired runs under protocol A (mean difference −0.05) and 10 of 15 under B (−0.03).
- Two things changed at once, the inputs and the VQC's learning rate (0.003 fixed, now 0.018–0.040 from E0), so this
  grid can't say which one caused it. E0 tuned on centralised training; no rate was tuned for federated training.

**Not the same as E0's numbers.** The centralised arm here is the federated comparison's reference: a fixed budget of
100 rounds × 50 steps, no early stopping. Compare it with the arms in this table, not with the E0 report's scores.

**Still on stand-in inputs:** the attack and defence grid (sections 0 and 0c).

## 0f. Attacks and robust aggregators on DATA-6 (24 Dec; `results/fed_attacks/summary/`)

Sections 0 and 0c on the real inputs, scored on the test block: `mlp_p3000` and `mlp_p64`, IID / sites / whole-family
sites, protocols A and B, 5 folds × 3 seeds, attacks none / `lf20` / `cs20web` / `cs20mirai`, FedAvg / median / trimmed
mean (β = 0.2). 180 of 180 tasks, 2,160 result files, one version of the code (`experiments/fed_attacks_final.py`; its
SHA-256 and those of the files it builds on are in every result file). Learning rates, rows and thresholds are section
0e's. **Run before the Gate 1 sign-off: internal until then.** The script was not committed yet when these runs started,
so under D14 they are not reported: the grid is run again from a clean checkout, with α = 0.5 added, and these tables are
replaced. The result files stay on the workstation; `summary.md`
has every table and `summary_runs.csv` one row per run. The `vqc` (protocol A) is still running. "Better", "worse" and
"lower" mean by more than 0.02.

**Check:** the 90 `mlp_p64` runs with no attack and FedAvg give the same test scores as section 0e's FedAvg runs.

**Web recall under Web suppression** (mean over 15 runs; under protocol B the Web type scored is one no site trained on):

| Model, protocol | Split | No attack, FedAvg | Attacked: FedAvg / median / trimmed mean | Robust rule against FedAvg: median, trimmed mean |
|---|---|---|---|---|
| `mlp_p3000`, A | IID | 0.54 | 0.20 / 0.46 / 0.42 | better 15/15, 15/15 |
| `mlp_p3000`, A | Sites | 0.36 | 0.06 / 0.09 / 0.06 | better 5/15, 4/15; worse 1/15, 2/15 |
| `mlp_p64`, A | IID | 0.35 | 0.22 / 0.30 / 0.28 | better 12/15, 12/15; worse 1/15, 1/15 |
| `mlp_p64`, A | Sites | 0.19 | 0.01 / 0.03 / 0.02 | better 2/15, 2/15; worse 2/15, 1/15 |
| `mlp_p3000`, B | IID | 0.61 | 0.30 / 0.54 / 0.50 | better 15/15, 15/15 |
| `mlp_p3000`, B | Sites | 0.58 | 0.16 / 0.27 / 0.26 | better 7/15, 9/15; worse 3/15, 2/15 |
| `mlp_p64`, B | IID | 0.58 | 0.36 / 0.60 / 0.61 | better 12/15, 12/15; worse 1/15, 1/15 |
| `mlp_p64`, B | Sites | 0.64 | 0.14 / 0.15 / 0.19 | better 4/15, 4/15; worse 4/15, 3/15 |

**Macro-F1 of a robust rule against FedAvg with no attacker, protocol A:**

| Split | `mlp_p64`: median / trimmed mean | `mlp_p3000`: median / trimmed mean |
|---|---|---|
| IID | 0.00 / 0.00 (lower in 1/15, 1/15) | 0.00 / 0.00 (lower in 0/15, 1/15) |
| Sites | −0.02 / 0.00 (lower in 9/15, 5/15) | 0.00 / 0.00 (lower in 3/15, 2/15) |
| Whole-family sites | **−0.14** / −0.04 (lower in **15/15**, 9/15) | **−0.04** / −0.01 (lower in **9/15**, 6/15) |

1. **Holds:** robust aggregation limits Web suppression on IID sites and fails on the sites split, for both model sizes
   and on Web types no site trained on.
2. **Holds, and costs more than the stand-in grid said:** median hurts whole-family sites with no attacker (protocol A: lower in
   24/30 runs, before 21/30; protocol B: 16/30; mean under A −0.14 for `mlp_p64`, before −0.06). For `mlp_p3000` both robust rules lose Mirai
   almost completely in 4/15 runs, and partly in a fifth, with nobody attacking (recall 0.99 → 0.72 and 0.71).
3. **Changed:** section 0c's Mirai finding under protocol B (0.59 → 0.26 on whole-family sites) does not hold up. Mirai
   types are in the test block in 3 of 5 folds, and `mlp_p3000` is lower in only 1 of those 9 runs. Under protocol A the
   effect is there: 0.99 → 0.66 under FedAvg, lower in 5/15 runs.
4. **Changed:** label flipping hurts IID sites more than before for `mlp_p3000` under FedAvg (−0.10 macro-F1, before
   −0.07); median and trimmed mean hold it to −0.02.
5. **Changed:** on IID sites the robust rules limit the attack but do not undo it (`mlp_p3000`: 0.46 and 0.42 under
   attack, 0.54 and 0.53 without).

## 1. FED-4 trial run: does federation help a site? (`results/fed4/trial_A_f0_r100_xNumber.json`)

VQC (64 parameters) and MatchedMLP (59), 100 rounds x 50 local steps, seed 0.

| Model | Split | Macro-F1 FedAvg / local-only mean / centralised | Unseen attack types, right family: FedAvg / local / central |
|---|---|---|---|
| MLP | IID | 0.448 (0.429) / 0.433 (0.426) / 0.439 (0.432) | - (every client holds every type) |
| MLP | Sites (10 x 8 types) | 0.300 (0.338) / 0.275 (0.286) / 0.439 (0.432) | 0.49 (0.53) / 0.33 (0.35) / 0.66 (0.65) |
| MLP | Whole-family sites | 0.253 (0.249) / 0.191 (0.193) / 0.439 (0.432) | 0.34 (0.37) / **0.00** (0.00) / 0.62 (0.60) |
| VQC | IID | 0.430 (0.441) / 0.426 (0.440) / 0.413 (0.435) | - |
| VQC | Sites | 0.368 (0.429) / 0.301 (0.280) / 0.413 (0.435) | 0.53 (0.59) / 0.31 (0.30) / 0.60 (0.61) |
| VQC | Whole-family sites | 0.275 (0.315) / 0.211 (0.200) / 0.413 (0.435) | 0.34 (0.40) / **0.00** (0.00) / 0.54 (0.56) |

- A site training alone never names the family of an attack type it never held (0.00); FedAvg names 34-53%
  (was 37-59%).
- Unseen types *detected* as attacks at 1% false alarms are about the same for FedAvg and local-only with the MLP
  (0.59 / 0.59 sites, 0.54 / 0.50 whole-family sites): telling attack from benign is learnable from any attack
  type; naming the family is what a site gains from the federation. With the VQC on the sites split FedAvg also
  detects more (0.58 against 0.34).
- Open point for E1: on whole-family sites the VQC under FedAvg catches 32% (29%) of attacks at 1% false alarms
  against 58% (63%) centralised; the MLP 65% (64%) against 64% (65%).
- Protocol B, where an attack type is missing from *every* site: section 1b.

## 1b. Protocol B: attack types no site ever held (`results/fed4/trial_B_f0_r100*_xNumber.json`)

Protocol B fold 0: the 8 validation attack types (CommandInjection, DDoS-SlowLoris, DDoS-SynonymousIP_Flood,
DDoS-UDP_Flood, DNS_Spoofing, DoS-TCP_Flood, Mirai-udpplain, Recon-HostDiscovery) are in no site's training rows.
Scores on those types, averaged over types (each type counts once, EVAL-1 2.4). Same settings as section 1.
Features are re-fitted on protocol B's training rows: `Header_Length, ack_count, Tot sum, Max, AVG, Std, Tot size,
Variance`.

| Model | Split | Detected at 1% false alarms: FedAvg / local / central | Right family: FedAvg / local / central |
|---|---|---|---|
| MLP 3,000 | IID | 0.69 / 0.62 / 0.67 | 0.53 / 0.51 / 0.53 |
| MLP 3,000 | Sites | 0.67 / 0.68 / 0.67 | **0.58 / 0.45** / 0.53 |
| MLP 3,000 | Whole-family sites | 0.65 / 0.63 / 0.67 | **0.39 / 0.30** / 0.53 |
| MLP 59 | IID | 0.64 / 0.64 / 0.64 | 0.53 / 0.50 / 0.47 |
| MLP 59 | Sites | 0.64 / 0.63 / 0.64 | 0.42 / 0.40 / 0.47 |
| MLP 59 | Whole-family sites | 0.64 / **0.55** / 0.64 | 0.27 / 0.30 / 0.47 |

- **Detection of a never-seen type does not depend on federation**: about two thirds are flagged federated, alone
  or pooled. "Not benign" is learnable from any attack type.
- **Naming its family: a small gain on fold 0, not consistent over folds** (section 0): with the 3,000-parameter
  MLP, FedAvg names the family of types no site held better than a site alone on fold 0 (0.58 against 0.45 on the
  sites split, 0.39 against 0.30 on whole-family sites); over 5 folds it is 0.45 against 0.39, higher in 4 of 5. At the VQC's size (59 parameters) the
  gain mostly disappears (0.42 against 0.40; 0.27 against 0.30 on whole-family sites).
- The same pattern as protocol A: what a site gains from federation is naming families, not detecting attacks.
- Not comparable with Checkpoint 1's 52% (XGBoost, counted over rows, test types).

**The VQC under protocol B is not reported: its training was unstable at the fixed learning rate.** The centralised
VQC caught only 12% of attacks at 1% false alarms (macro-F1 0.229), and its IID FedAvg run peaked at macro-F1 0.31
in round 5 and fell to 0.18. A probe of the centralised VQC on the same data (`results/fed4/vqc_lr_probe_B_f0.json`,
`experiments/fed4_vqc_lr_probe.py`, seed 0):

| Learning rate | Inputs | Macro-F1 | Caught at 1% FPR |
|---|---|---|---|
| 0.01 (the FED-4 setting) | stand-in | 0.229 | 0.12 |
| 0.003 | stand-in | 0.282 | 0.40 |
| 0.001 | stand-in | 0.251 | 0.34 |
| 0.01 | + log1p on `Variance` (DATA-6 step 1) | 0.304 | 0.35 |
| 0.003 | + log1p on `Variance` | 0.300 | 0.43 |

The collapse comes from the learning rate (0.12 -> 0.40 by lowering it) and partly from the heavy-tailed input
(`Variance` without a log squeezes most rows into a small angle range). Both are fixed by work already planned: the
per-fold tuning of D11 part 2 (Nouran) and DATA-6's log rule (Ganna). The federated VQC was re-run at lr 0.003 over
5 folds (section 0b); the runs with both fixes wait for D11 part 2 and DATA-6.

## 2. Attacks against FedAvg and the robust aggregators (`results/fed2/attacks_A_f0_mlp_p3000_s0_xNumber.json`)

3,000-parameter MLP (the VQC-sized models do not learn Web), 50 rounds, 20% malicious clients, seed 0.

| Split | Attack | FedAvg | Median | Trimmed mean |
|---|---|---|---|---|
| IID (50 clients) | none: Web recall | 0.53 (0.54) | 0.50 (0.51) | 0.54 (0.54) |
| IID | Web suppression: Web recall | **0.24** (0.22) | **0.53** (0.50) | **0.48** (0.49) |
| IID | label flipping: macro-F1 change | -0.030 (-0.064) | -0.002 (-0.017) | +0.004 (+0.003) |
| Sites (10) | none: Web recall | 0.32 (0.22) | 0.28 (0.16) | 0.23 (0.18) |
| Sites | Web suppression: Web recall | **0.03** (0.00) | **0.00** (0.00) | **0.00** (0.00) |
| Sites | Web suppression: Web rows called Benign | 0.71 (0.66) | 0.23 (0.23) | 0.49 (0.37) |
| Any | Mirai suppression | no effect (Mirai stays 0.97-0.99: many sites hold it) | | |

- When sites hold similar data, median and trimmed mean stop both attacks. When each site holds different attack
  types (the setting federation is for), none of them protects Web: the threat model's hypothesis
  (`docs/THREAT_MODEL.md` section 5), now measured on one seed, with and without `Number`.
- The attack moves macro-F1 by only 0.01-0.08 while Web disappears: per-family scores are needed to see it.

## 3. Robust aggregators with no attacker (FED-6 control, `results/fed6/*_xNumber.json`)

| Runs | IID: macro-F1 cost of median / trimmed mean | Whole-family sites: median vs FedAvg |
|---|---|---|
| 64-parameter MLP, seeds 0, 1, 2; 3,000-parameter MLP, seed 0 | within 0.006 in all 4 runs (was 0.007) | lower in 3 of 4 runs (0.141 vs 0.253, 0.224 vs 0.307, 0.253 vs 0.325; higher once: 0.169 vs 0.115). Same 3 of 4 as with `Number` |

- Per-family recall swings by up to +-0.3 between DDoS and DoS from run to run, in opposite directions: the known
  DDoS-vs-DoS confusion (same protocols, same packet shapes), not an effect of the aggregator or of `Number`.

**Correction:** the first single-seed run showed BruteForce falling from 0.85 (FedAvg) to 0.01 (median) on
whole-family sites. Seeds 1 and 2 did not repeat it (FedAvg BruteForce 0.00 in both), so that claim is withdrawn:
the robust aggregators can cost detection on skewed sites, but which family is lost varies from run to run.

## 4. Federated trees, D12 (`results/fed5/`, with `Number`; not re-run)

Per-site XGBoost averaged on the server: 0.576 (IID), 0.525 (sites), 0.444 (whole-family sites) against 0.584
pooled; each site alone 0.536 / 0.347 / 0.229. Histogram-based federated XGBoost is not in the pinned build
(`USE_FEDERATED: False`). D12's conclusion rests on the build, not on these scores.

## 5. Live demo (`demo/FEDERATED_LIVE.md`)

Server and 3 sites as separate programs over the post-quantum channel, with a browser dashboard. Site 2 honest
until round 12, then hiding Web, FedAvg: Web 54-81% in rounds 3-11, 8% at round 12, about 10% after, macro-F1
steady near 0.25. The same attack against median: Web stays 40-90%. (Recorded with `Number`; the demo now
excludes it too.)

## What improved the scores, and what is still missing

- Bigger model and longer training: IID FedAvg macro-F1 0.43 (59 parameters, 20 rounds) -> 0.54 (3,000 parameters,
  50 rounds, without `Number`), against 0.58 for XGBoost on the same data (with `Number`).
- Still missing (other areas): DATA-6 features with the redundancy rule (Ganna), tuning (Nouran), EVAL-1 metrics
  (Sheghaf), the Benign share of the training sample (Benign is 3.3% of rows; Benign recall is often low, D11 part
  2, Nouran), and 5 folds x 3 seeds on the workstation.
- Done 25 Nov: the unseen-type test under protocol B (section 1b). The VQC part waits for tuned settings (D11
  part 2) and DATA-6.
