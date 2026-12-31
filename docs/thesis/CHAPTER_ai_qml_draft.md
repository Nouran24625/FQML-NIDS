# Quantum and classical models for leakage-aware intrusion detection — draft (Nouran)

**Status:** draft of sections 1–5, 7 and 8, written 4 Dec 2026 from `docs/thesis/OUTLINE_ai_qml.md`; section 7's
fold-0 privacy results added Thu 31 Dec 2026.
Section 6 (results) is filled after Gate 1 (18 Dec) from the E0 report.
- **Background and method text** is meant to stay.
- **Numbers** are marked with their source and status, as in the attacks-and-defences chapter:
  *[checkpoint 1]*, *[DATA-4]*, *[Q-1]*, *[Q-1b, real rows]*, *[PRIV-3, #68]*, *[D9 check, fold 0]*, *[PRIV-4, fold 0]*. No E0 result
  appears before section 6.
- **References** marked † are to be checked against the bibliography before submission.

---

## 1. Why this comparison is hard to do fairly

Quantum machine learning is often proposed for intrusion detection on the grounds that a quantum circuit can
represent rich functions with few parameters. Testing that claim needs a comparison in which the quantum model
can only win by detecting attacks better, not by being tested on easier data or against weaker rivals. We found
that on CICIoT2023, the dataset this chapter uses (Neto et al., 2023†), three things can make a comparison look
better than it is, and we measured each one before running any comparison.

**Leakage from the split.** CICIoT2023 contains many identical records: 61.1% of rows have at least one exact
copy elsewhere in the dataset *[DATA-4]*. A random split of rows into training and test therefore places copies
of test records in the training data, and part of the test score measures memory, not detection. Splitting each
attack type in time instead (protocol A, section 5) lowered XGBoost's 8-class macro-F1 from 0.628 to 0.575
*[checkpoint 1]*. Even under protocol A, 67–73% of test rows still have an exact twin in the training block
*[DATA-4]*, so we also report every score on the rows without one.

**Shortcut features.** Two of the dataset's features describe how the data was recorded rather than the traffic.
`IAT` is removed because removing it costs nothing measurable and published audits tie it to the capture setup
(D9); on our data it separates DDoS from DoS at most 0.565 (IAT-DOC, #80). `Number` is the size of the packet window the authors used, 100 packets for
DDoS, DoS and Mirai and 10 for the rest, so it tells a model which family it is looking at. Without `Number`,
attack types a model never saw are caught at 1% false alarms in 51.9% of cases instead of 98.0% *[checkpoint 1,
protocol B]*: the earlier score came from the recording setting. Both features are removed from every model. A
later check of two window-correlated features, `Tot sum` and `Rate`, is described in section 5.

**Unequal rivals.** A quantum model compared only with a large network, or a poorly tuned one, can neither win
nor lose meaningfully. We compare the circuit with classical models of the same size, with a classical model of
the same mathematical form (sections 2 and 4), and give every model the same data and tuning budget.

All decision rules were written in a pre-registration before any model was tuned (`docs/PREREG_E0.md`, final
24 Nov 2026). Later changes are dated and listed with their reason. A negative result is reported as a result:
the circuit is not re-tuned after the fact to change it.

## 2. The quantum model

**Circuit.** The variational quantum circuit (VQC) works on 8 qubits, one per input feature, with each feature
scaled to [0, π]. In each of 3 layers, every qubit is rotated by its feature value (`RY(x_q)`, so the data is
re-uploaded in every layer), then by two trainable angles (`RZ(θ1)`, `RY(θ0)`), and neighbouring qubits are
then entangled by a chain of CNOT gates (q → q+1). This gives 48 trainable angles. The order `RZ` before `RY`
matters: in an earlier version the last layer's `RZ` angles were followed only by CNOTs and the measurement, so
8 of the 48 angles could never change the output. Version 2 has none (D6). A chain rather than a ring was chosen
because it maps onto IBM's heavy-hex chips without extra gates: 21 two-qubit gates instead of 60 (D7).

**Readout.** The expectation value of Z on the qubits is mapped to the 8 class scores. In the *local* readout,
class k reads one qubit with its own scale and bias, which gives 64 trainable parameters for `vqc`. In the
*linear* readout, every class score is a weighted sum over all 8 qubits, which gives 120 parameters (`vqc_lin`).

**The entanglement control.** Whether entanglement helps is tested by removing the CNOTs. With the local
readout, this would be unfair: without CNOTs each qubit only ever sees its own feature, so each class score
would depend on a single feature. The entanglement-free model `vqc_noent` therefore uses the linear readout,
and it is compared with `vqc_lin`, which has the same readout and the CNOTs (Q-2).

**What the circuit can represent.** Because each feature enters through rotations repeated in 3 layers, every
output of the circuit is a trigonometric polynomial of the inputs: a weighted sum of `cos(w·x)` and `sin(w·x)`
terms whose frequency vectors `w` have whole-number entries between −3 and 3 (Schuld, Sweke and Meyer, 2021).
For a single feature, the frequencies −3 … 3 occur with multiplicities (1, 6, 15, 20, 15, 6, 1)/64. The
trainable angles choose the coefficients of these terms. This defines the circuit's function class, and with it
the classical model it must beat (section 4).

**Simulation.** All models in this chapter are trained on an exact state-vector simulation written in PyTorch
(D1). It agrees with PennyLane to within 4.0 × 10⁻¹⁶ on outputs and 1.1 × 10⁻¹⁵ on gradients, and with
Qiskit's circuit for every variant, and it runs 2–3 times faster on one CPU thread than PennyLane.

## 3. Shots: what measurement would cost

A real quantum computer does not return exact expectation values: each one is estimated from a finite number of
measurements (*shots*), and gradients are estimated with the parameter-shift rule from shifted circuits. The
simulator can reproduce this (Q-1): with S shots, the noise in each expectation value falls as 1/√S.

**Training cost.** On a T4 GPU, shot-based training costs about the same as exact training at batch size 64 and
about 3 times as much at batch size 256 *[Q-1]*.

**Shot noise against privacy noise.** Differentially private training (section 7) also adds noise to every
gradient, so the two can be compared on one scale. For a batch of B rows, clipping norm C and noise multiplier σ,
shot noise matches DP noise at S* = κB/(σ²C²) shots, where κ measures how noisy one model's per-row gradients are
under shots. Measured on real training rows *[Q-1b, real rows]*: κ = 1.31 for `vqc` and 0.75 for `vqc_lin` and
`vqc_noent`, so S* = 335, 192 and 193 at B = 256, C = 1, σ = 1. At 1,024 shots, privacy noise therefore
dominates, and shots add at most about 15% to the total noise for `vqc` and about 9% for the other two circuits.

**Use in E0.** Every circuit is trained exactly and also scored with 1,024 shots at test time, and a shot-trained
`vqc` subset measures whether shot training itself costs accuracy (E5). Shot scores are reported beside exact
scores and never used to decide a comparison.

## 4. Classical rivals

**Same size: the MatchedMLP and the size ladder.** The closest classical counterpart to `vqc` is a one-hidden-
layer network on the same 8 inputs. With 8 inputs and 8 outputs, such a network has 17h + 8 parameters for h
hidden units, so 59 parameters (h = 3) is the nearest to the circuit's 64: this is the MatchedMLP `mlp_p64`.
`mlp_p120` (127 parameters) plays the same role for `vqc_lin`. A ladder of networks from 59 to 3,000
parameters, trained identically, gives a curve of score against size. Reading the circuit's score off that
curve gives its *classical-equivalent size*: the number of classical parameters that do as well.

**Same function class: random Fourier features.** A circuit's advantage could come from its feature map, the
sines and cosines of section 2, rather than from anything quantum. The RFF model tests this (Landman et al.,
2022). It draws 256 frequency vectors from the circuit's own frequency distribution, computes the matching
`cos(w·x)` and `sin(w·x)` features classically, and trains a linear layer on them (4,104 parameters). If the
circuit cannot beat RFF, the quantum part adds nothing a cheap classical model of the same form cannot do.

**Reference models.** Logistic regression, a large MLP (2 × 256 hidden units), XGBoost and Random Forest, on the
top 8 and on all 35 features, at 5,000 and 50,000 rows per attack type. They are not rivals in the decision; they
show how far a small model is from the best classical detectors.

## 5. Experimental protocol (E0)

**Data and features.** After cleaning (D8), CICIoT2023 has 46,775,660 records in 33 attack types and benign
traffic, grouped into 8 classes: Benign, DDoS, DoS, Recon, Web, BruteForce, Spoofing and Mirai. Duplicates are
marked, not deleted. Of the 37 features, `IAT` and `Number` are removed (section 1). The remaining 35 are
prepared separately for each fold, using only that fold's training rows (DATA-6): heavy-tailed features are log-
transformed, all are clipped at the 1st and 99th percentiles and scaled to [0, π], and a top 8 is chosen by
mutual information with the label, skipping any feature that is a near-copy (Spearman |ρ| ≥ 0.95) of one already
chosen. The 8-input models use that top 8; the reference models also run on all 35.

**Protocols.** *Protocol A* decides. Inside every attack type and the benign capture, records are split in time
into 5 consecutive blocks with a 100-row gap between them (D8a); each fold tests on one block and trains on
earlier and later ones, so test traffic is never a near neighbour of training traffic. *Protocol B* holds attack
types out of training whole: each of 5 folds holds out 4–9 types, up to 3 from one family, and some families have
none held out in a given fold; it tests whether a model detects the held-out types and names their family. *Protocol C*
scores the protocol A models on CICIoMT2024 (Dadkhah et al., 2024†), a second dataset from the same laboratory,
on the five families both datasets share (D16); nothing is trained or tuned on it. B and C are reported beside
A but cannot create or remove a result.

**`Tot sum` and `Rate`.** Two kept features, the total bytes in a capture window and the packet rate, correlate
with the window size that made `Number` a shortcut. Before checking them, we wrote down when a feature counts as
a shortcut: it must separate the two window sizes on its own almost as well as `Number`, *and* removing it must
sharply lower unseen-type detection under protocol B while protocol A barely changes (D9, 3 Dec). Neither
feature meets the rule: removing `Tot sum` costs protocol A 0.070–0.078 macro-F1 (0.10 with `Rate` removed too), so they carry real traffic
information. But with the top 8, unseen-type detection under protocol B fell from 0.974 to 0.787 without
`Tot sum` and to 0.492 without both *[D9 check, fold 0]*. Both are kept, and a protocol B sensitivity check
without them is reported beside the main results.

**Training.** Every model in the comparisons and on the ladder trains on the same sample: up to 5,000 records per
attack type (seven small types have only 701–3,416), with class weights proportional to 1/√(family size), so
small families count more without a full rebalance. Each model is tuned in the same way: 12 settings fixed in
advance, the best chosen on the fold's validation block, early stopping on a fixed validation sample, batch size
256. The final model scores its test block once. Every setting runs on 5 folds × 3 seeds.

**Metrics.** Two scores decide: 8-class macro-F1, and 7-class macro-F1 with DDoS and DoS merged, computed from
the same predictions (D17). Detection is reported as the share of attacks caught when 1% or 0.1% of benign
traffic raises an alarm (threshold set on validation), and as the mean of that rate over the 33 attack types, so
that large flood types cannot hide weak ones. Binary F1 is not used: on this data it stayed near 1 while a third
to a half of benign traffic raised alarms *[checkpoint 1]*.

**Statistics.** For each of six comparisons (section 6), seed scores are averaged within a fold and the five
paired fold differences are tested with the corrected resampled t-test (Nadeau and Bengio, 2003). Its correction
term, the ratio of test to training rows (about 1/3 here), widens the interval to account for folds sharing
training data. The six p-values are Holm-adjusted at α = 0.05. A comparison is a win or a loss only if its
adjusted p-value is below 0.05; a win smaller than 0.01 macro-F1 is called negligible. The difference between
two tunings of the same network sets the level below which no difference is interpreted.

## 6. Results

*Filled after Gate 1 from the E0 report: the six comparisons under A with B and C beside them; classical-
equivalent sizes; the gap to the best classical models; attack types that fail; no-twin scores; entanglement;
shot scores.*

## 7. Small models under privacy

**Method.** Each model is trained with DP-SGD (Abadi et al., 2016): rows enter a batch by Poisson sampling, each
row's gradient is clipped to norm C = 1, Gaussian noise with standard deviation σC is added to the sum, and the
privacy spent is tracked with the Rényi accountant (Mironov, 2017), with the PRV accountant beside it as a check
(D13). The guarantee covers one record (example-level ε) with δ = 10⁻⁶; it makes no claim about a device or a
whole site. For the circuits, per-row gradients come from our simulator, since the standard library (Opacus)
cannot differentiate through it.

**Correctness checks** *[PRIV-3, #68]*. On the same network and rows, our implementation and Opacus give the
same noise multiplier (0.538 at ε = 8), the same privacy spent (7.995 and 7.999), identical per-row gradients
on a shared batch, and the same Poisson batch sizes. The pre-specified accuracy check compared one seed: it
passed at ε = 1 (0.440 and 0.441) and failed at ε = 8 by 0.002 (gap 0.052 against a limit of 0.05), and it is
reported as failed. A follow-up over 25 seeds found a mean gap of +0.003 (95% interval −0.014 to +0.020): the
single-seed difference was chance: the gap between the two implementations varies from seed to seed with a
standard deviation of 0.040. A canary
audit, which makes 1,000 marked records, includes each in the training data with probability 1/2 (484 were in
training) and tries to tell which were used, detects
leakage when no privacy is applied (184 of 200 guesses correct) and finds none beyond the promised ε at ε = 8 or
ε = 1.

**The pilot (PRIV-4).** Eleven models, `vqc`, `vqc_noent`, RFF, logistic regression and the 7 ladder MLPs
(`vqc_lin` is not included), are trained at
ε ∈ {∞, 8, 4, 1}, on protocol A fold 0 with 5 seeds (220 runs; plan fixed in `docs/notes/PRIV4_plan.md`
before any run). The measured quantity is the accuracy *lost* to privacy at each ε against model size: whether
a small circuit loses less, more or the same as classical models of its size. The fold-0 results follow; the
other four folds are added for `vqc` and `mlp_p64` (Amendment 1 of the plan).

### Results on fold 0 *[PRIV-4, fold 0]*

Every number below comes from the 220 result files in `results/priv4_preliminary/runs/` and their summary
(`results/priv4_preliminary/summary.md`, `python -m experiments.priv4_summary`; #69, #126). All 220 runs
finished and none failed.

**What ran.** Training used 150,748 rows (5,000 per attack type), δ = 10⁻⁶, clip norm C = 1 and expected batch
256; the noise multiplier was 0.645 at ε = 8, 0.823 at ε = 4 and 2.012 at ε = 1. Each model kept its
non-private learning rate from E0's fold-0 tuning (logistic regression from its own non-private tuning with the
same 12-trial budget, since E0's logistic regression is scikit-learn). The ε = ∞ arm runs the same DP-SGD loop
with no clipping and no noise, so the loss isolates clipping plus noise. The test block (9,355,117 rows) was
scored once per run. "Lost" is the score at ε = ∞ minus the score at the given ε for the same seed, averaged
over the 5 seeds, with a 95% t-interval; a positive number is a loss.

**Table 7.1. Mean detection at 1% FPR (recall averaged over the 33 attack types).**

| Model | Parameters | ε = ∞ | Lost at ε = 8 | Lost at ε = 4 | Lost at ε = 1 |
|---|---|---|---|---|---|
| `vqc` | 64 | 0.588 | 0.009 [−0.028, 0.045] | 0.021 [−0.036, 0.078] | 0.034 [−0.011, 0.079] |
| `vqc_noent` | 120 | 0.622 | 0.011 [−0.010, 0.032] | 0.029 [−0.010, 0.069] | 0.056 [0.014, 0.098] |
| `rff` | 4,104 | 0.630 | 0.010 [−0.001, 0.020] | 0.012 [0.000, 0.024] | 0.014 [0.008, 0.019] |
| `logreg` | 72 | 0.625 | 0.009 [0.004, 0.015] | 0.009 [0.005, 0.013] | 0.008 [0.000, 0.016] |
| `mlp_p64` | 59 | 0.623 | 0.023 [0.006, 0.040] | 0.015 [−0.002, 0.033] | 0.011 [−0.017, 0.038] |
| `mlp_p120` | 127 | 0.637 | 0.021 [0.001, 0.041] | 0.008 [−0.008, 0.025] | 0.010 [−0.008, 0.028] |
| `mlp_p128` | 127 | 0.613 | −0.008 [−0.031, 0.014] | −0.009 [−0.028, 0.009] | −0.016 [−0.032, 0.001] |
| `mlp_p256` | 263 | 0.650 | 0.016 [0.001, 0.032] | 0.016 [−0.001, 0.034] | 0.037 [0.008, 0.067] |
| `mlp_p512` | 518 | 0.655 | 0.015 [0.003, 0.028] | 0.021 [0.005, 0.036] | 0.022 [0.012, 0.031] |
| `mlp_p1000` | 994 | 0.658 | 0.023 [0.010, 0.037] | 0.027 [0.017, 0.036] | 0.027 [0.018, 0.036] |
| `mlp_p3000` | 3,000 | 0.662 | 0.063 [0.018, 0.108] | 0.051 [0.028, 0.075] | 0.536 [0.182, 0.890]* |

\* Mostly a tie at the alarm threshold, not lost ranking ability; see "Threshold ties" below.
`mlp_p120` and `mlp_p128` build the same network (127 parameters); E0 tuned them separately (different trial
lists and chosen learning rates), so both are shown.

**Table 7.2. Test 8-class macro-F1 (all rows).**

| Model | Parameters | ε = ∞ | Lost at ε = 8 | Lost at ε = 4 | Lost at ε = 1 |
|---|---|---|---|---|---|
| `vqc` | 64 | 0.400 | 0.030 [−0.004, 0.063] | 0.023 [−0.022, 0.068] | 0.030 [−0.021, 0.081] |
| `vqc_noent` | 120 | 0.420 | 0.016 [−0.017, 0.048] | 0.015 [−0.013, 0.043] | 0.055 [0.021, 0.090] |
| `rff` | 4,104 | 0.459 | 0.027 [0.023, 0.031] | 0.027 [0.024, 0.031] | 0.032 [0.024, 0.040] |
| `logreg` | 72 | 0.406 | 0.029 [0.023, 0.035] | 0.030 [0.024, 0.035] | 0.033 [0.017, 0.048] |
| `mlp_p64` | 59 | 0.388 | 0.026 [−0.005, 0.057] | 0.014 [−0.013, 0.040] | 0.012 [−0.014, 0.038] |
| `mlp_p120` | 127 | 0.432 | 0.038 [−0.018, 0.095] | 0.038 [0.001, 0.075] | 0.023 [−0.018, 0.065] |
| `mlp_p128` | 127 | 0.421 | 0.033 [−0.023, 0.089] | 0.031 [−0.020, 0.082] | 0.032 [−0.007, 0.070] |
| `mlp_p256` | 263 | 0.462 | 0.052 [0.028, 0.077] | 0.037 [0.000, 0.074] | 0.062 [0.034, 0.090] |
| `mlp_p512` | 518 | 0.483 | 0.038 [0.000, 0.075] | 0.050 [0.012, 0.088] | 0.052 [0.012, 0.092] |
| `mlp_p1000` | 994 | 0.493 | 0.053 [0.031, 0.075] | 0.049 [0.023, 0.074] | 0.076 [0.035, 0.117] |
| `mlp_p3000` | 3,000 | 0.488 | 0.056 [0.014, 0.098] | 0.066 [0.024, 0.109] | 0.073 [0.028, 0.119] |

Figures: `results/priv4_preliminary/summary_mean_detection_fpr_1pct.png` and `summary_c8_macro_f1.png` (loss
against parameter count, one line per ε).

**Detection costs little.** At ε = 8, every model except `mlp_p3000` loses at most 0.023 of mean detection; at
ε = 1, at most 0.056 (`vqc_noent`). Logistic regression and RFF lose at most 0.014 at any ε, and `mlp_p128`
loses nothing measurable at any ε.

**Macro-F1 costs more, and more for larger networks.** On the MLP ladder, the F1 lost at ε = 1 grows from 0.012
(59 parameters) to 0.073–0.076 (994 and 3,000 parameters); at ε = 8, from 0.026 to 0.053–0.056. Larger networks
still score higher with privacy: at ε = 1, `mlp_p512` reaches 0.431 and RFF 0.428, against 0.376 for `mlp_p64`.

**The VQC loses about as much as its size-matched MLP.** `vqc` loses 0.030, 0.023 and 0.030 of macro-F1 at
ε = 8, 4 and 1, and 0.009, 0.021 and 0.034 of detection; every one of these intervals includes zero. `mlp_p64`
loses 0.026, 0.014 and 0.012 of F1. The intervals overlap at every ε, so no difference between the circuit and
its matched MLP is claimed from 5 seeds on one fold. With privacy their scores stay close: macro-F1 0.370 for
`vqc` and 0.362 for `mlp_p64` at ε = 8, and 0.370 against 0.376 at ε = 1. The pilot is descriptive, as its plan
fixed: it says nothing about whether a model leaks less (that is PREREG_MIA's question).

**The loss barely depends on ε for the small models.** For `vqc` (0.030, 0.023, 0.030), RFF (0.027, 0.027,
0.032) and logistic regression (0.029, 0.030, 0.033), going from ε = 8 to ε = 1 adds almost nothing to the F1
lost. This suggests that clipping, which every private run has, accounts for most of the loss rather than the
amount of noise. The pilot has no clipping-only arm, so this is not tested. C = 1 clipped 41–64% of per-sample
gradients over training for every model except RFF (18–19%).

**Privacy actually spent.** σ is set for 100 epochs and most runs stop earlier on validation, so the spent ε is
below the target. RDP ε spent: target 8, median 4.81 (range 3.99–8.00); target 4, median 2.42 (1.97–3.99);
target 1, median 0.51 (0.37–0.99). The PRV accountant gives lower values (medians 4.08, 2.02 and 0.48). The
tables are labelled by target ε; each run's spent ε is in its result file.

**Threshold ties.** For `mlp_p3000` at ε = 1, the 1% threshold is exactly 1.0 in 4 of 5 seeds: at least 1% of
benign validation rows share the top score, an alarm needs a score above the threshold, so those runs detect
nothing (the fifth seed detects 0.630). Its ROC-AUC is still 0.971 on average (0.955–0.988). The 0.536 is
reported as the pre-specified measure gives it, with this note, as the E0 report does for the same tie in
Random Forest.

**Secondary measures.** On test rows with no twin in training (32.5% of fold 0's test rows), F1 losses are
similar to those on all rows (`vqc` 0.047, 0.037, 0.045; `mlp_p64` 0.022, 0.009, −0.004). Detection at 0.1% FPR
is not interpreted: the 0.1% threshold is exactly 1.0 in 32 of the 165 private runs and in none of the 55
non-private runs, so its means mix real losses with ties.

**Cross-check against E0** *[E0 final tables, 29 Dec]*. The plan (section 5) puts each model's E0 fold-0 seed-0
test score beside its ε = ∞ arm as a check of the pipeline (`results/results_log.csv`, #127). Both use the same
150,748 training rows, the same learning rate and the same scoring; they differ in the training loop (E0's
`fit` on shuffled batches, PRIV-4's DP-SGD loop on Poisson batches), so equal seeds do not give equal runs and
the check is for agreement, not identity. `logreg` has no E0 run.

**Table 7.3. E0 fold 0, seed 0 beside the PRIV-4 ε = ∞ arm (mean over 5 seeds [range]).**

| Model | Macro-F1, E0 | Macro-F1, ε = ∞ | Detection, E0 | Detection, ε = ∞ |
|---|---|---|---|---|
| `vqc` | 0.444 | 0.400 [0.370, 0.445] | 0.592 | 0.588 [0.543, 0.612] |
| `vqc_noent` | 0.430 | 0.420 [0.407, 0.434] | 0.614 | 0.622 [0.618, 0.630] |
| `rff` | 0.471 | 0.459 [0.455, 0.464] | 0.631 | 0.630 [0.624, 0.632] |
| `mlp_p64` | 0.412 | 0.388 [0.365, 0.410] | 0.644 | 0.623 [0.607, 0.644] |
| `mlp_p120` | 0.455 | 0.432 [0.407, 0.447] | 0.642 | 0.637 [0.629, 0.645] |
| `mlp_p128` | 0.415 | 0.421 [0.404, 0.439] | 0.626 | 0.613 [0.606, 0.628] |
| `mlp_p256` | 0.489 | 0.462 [0.442, 0.479] | 0.651 | 0.650 [0.639, 0.664] |
| `mlp_p512` | 0.474 | 0.483 [0.448, 0.500] | 0.651 | 0.655 [0.643, 0.668] |
| `mlp_p1000` | 0.503 | 0.493 [0.481, 0.510] | 0.655 | 0.658 [0.650, 0.666] |
| `mlp_p3000` | 0.518 | 0.488 [0.454, 0.516] | 0.657 | 0.662 [0.655, 0.668] |

Mean detection agrees: E0's seed-0 score is within 0.021 of the ε = ∞ mean for every model (+0.003 on average)
and inside the five-seed range for 9 of 10 (`vqc_noent` is 0.004 below it). Macro-F1 agrees less closely: E0's
seed-0 score is higher than the ε = ∞ mean for 8 of 10 models, by 0.016 on average and at most 0.044 (`vqc`),
and above the five-seed range for 5 models (`rff`, `mlp_p64`, `mlp_p120`, `mlp_p256`, `mlp_p3000`) by at most
0.010. Against the mean of E0's three fold-0 seeds the difference is 0.006 on average (higher for 6 of 10). No
pipeline fault shows; whether the DP-SGD loop scores slightly lower F1 than E0's loop even without clipping or
noise is not tested here. The losses in Tables 7.1 and 7.2 compare PRIV-4 runs with each other, so they do not
depend on this difference.

**Five folds (pending).** Table 7.4 (detection and macro-F1 lost for `vqc` and `mlp_p64` on folds 0–4) comes
from the 160 runs of Amendment 1 (seeds averaged within each fold, then the corrected interval over folds, as in
the E0 report). Due Fri 15 Jan; if a fold is missing then, the table names it instead of giving a number.

### Limits of the privacy result

- **One fold, 5 seeds.** Intervals are over seeds only; whether the pattern holds across time periods is what
  folds 1–4 test.
- **Example-level privacy only.** ε covers one row. 61.1% of rows have at least one exact copy (D8), so a record
  that appears k times is protected only as a group of k, and k is unknown. No device- or site-level claim is
  made (D13).
- **The learning rate was chosen on non-private runs of the same fold** (D13). ε covers training at that learning
  rate, not the choice of it.
- **Simulation without shots.** Private circuits were trained and scored exactly; shot noise would add to the DP
  noise (Q-1b: at most about 15% for `vqc` at 1,024 shots).
- **No leak verdict.** The canary audit above checks the implementation; whether any model leaks is membership
  inference, with Stage 1 an optional extra after the Gate 1 sign-off and the verdict (LiRA) in Phase 3.

## 8. Limits

- **Simulation, not hardware.** The circuits are simulated exactly; shot scores show the effect of finite
  measurement, but not of hardware noise. Running on a quantum computer is a later experiment (E6).
- **Eight features, eight qubits.** Each circuit sees only the top 8 features, because one qubit carries one
  feature. The reference models show what the remaining 27 features add.
- **One deciding dataset.** All decisions rest on CICIoT2023; protocol C on CICIoMT2024 tests transfer to a
  second dataset from the same laboratory, not to arbitrary networks.
- **Small training samples by design.** 5,000 rows per attack type keeps every compared model on the same data.
  Whether the ranking depends on that size is tested at 20,000 rows for `vqc` and `mlp_p64`.
- **Example-level privacy only.** Phase 1's ε protects single records, not a device's or a site's whole traffic.
- **Recording assumptions.** Time-blocked splits assume that record order follows capture time within each file,
  as the dataset's file structure suggests but does not document.
