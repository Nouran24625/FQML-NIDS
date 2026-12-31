# E0 report: does a small VQC beat classical models of the same size on CICIoT2023?

**FQML-NIDS · Gate 1, Thu 31 Dec 2026 · Owner: Nouran · Tables: Sheghaf (EVAL-4) · Data: Ganna · Review: Kareem**
**Status: final for the Gate 1 sign-off (Thu 31 Dec 2026). Every number from the E0 tables was checked against the final tables of
29 Dec (#127, all 705 runs). Every change in the table below is approved or superseded; the 31 Dec row
counts only once all four have approved #132.**

## Summary

On CICIoT2023 with leakage-free testing (time-blocked folds, unseen attack types, IAT and `Number` removed), the
pre-registered decision under protocol A is: **negative result: under leakage-free testing the VQC shows no
advantage over classical models of equal size or of its own function class.** All four comparisons with
`mlp_p64` and RFF show no detectable difference, and the VQC's mean is below both rivals in every one.
Entanglement (`vqc_lin` vs `vqc_noent`): **no detectable effect** (mean difference −0.0003 on 8 classes). The VQC
(64 parameters) scores like an MLP **below `mlp_p64` (59 parameters)** in three of five folds (median below 59,
largest 102). The best classical model, Random Forest on all 35 features at N = 50,000, is 0.2091 8-class
macro-F1 above it (0.6348 against 0.4256). No quantum advantage is claimed.

## 1. Setup

E0 follows the pre-registration `docs/PREREG_E0.md` (final 24 Nov 2026, fixed before any tuning). Every change
made after that date is listed at the end of this section with its date and reason.

**Data.** CICIoT2023 after cleaner v1 (D8): 46,775,660 records, each summarising a window of 10 or 100 packets, in 33
attack types and benign traffic, grouped into 8 classes (Benign, DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai).
Duplicate records are marked, not deleted. On the 35 model inputs, 73.9% of records have at least one exact copy in
the file, and 39.2% sit in a group of identical rows that carries labels of more than one family. Because of that,
no model on these features can exceed 0.955 8-class and 0.997 7-class macro-F1 on protocol A test folds (DATA-4
ceiling). Two of the dataset's 37 features are never model inputs: `IAT` (D9: removing it costs
nothing measurable, and published audits tie it to the capture setup; on our data it separates DDoS from DoS at
most 0.565, IAT-DOC #80), and `Number`, the packet-window size the dataset was recorded with (D9 addition; dropping it merges no rows, so every
ceiling and twin share is the same with 35 or 36 features). Without `Number`,
unseen attack types caught at 1% FPR under protocol B fell from 98.0% to 51.9% in the 24 Nov check, so most of
that earlier detection came from the recording setting, not the traffic. The remaining 35 features are scaled to
[0, π] and a top 8 is chosen per fold, using that fold's training rows only (DATA-6).

**Splits.** *Protocol A* (decides): inside every attack type and the benign capture, records are split in time
into 5 blocks with a 100-row gap between blocks (D8a). Each fold holds out one block per type for testing, uses the
next block cyclically for validation and trains on the remaining three, with gaps at the boundaries.
A random split instead lets exact copies of test rows into training and inflated 8-class macro-F1
by about 5 points in Checkpoint 1 (XGBoost: 0.628 random vs 0.575 time-blocked). *Protocol B* (reported): each of 5
folds holds 4–9 attack types out of training whole, up to 3 from one family (some families have none held out in
a given fold), to test types a model has never seen. *Protocol C*
(reported): the protocol A models are scored on CICIoMT2024, a second dataset from the same lab, on the
families both share; nothing is trained or tuned on it (D16). It is reported under the 19 Dec amendment (#101
merged on 22 Dec and all 90 runs finished on 19 Dec, both before the Wed 23 Dec 12:00 cut-off).

**Models.** The circuit `vqc` (top-8 inputs, 3 layers, chain entanglement, 64 parameters) and two 120-parameter
variants with a linear readout: `vqc_lin` (with entanglement) and `vqc_noent` (the same circuit without CNOTs).
Its rivals are the MatchedMLP `mlp_p64` (59 parameters, the closest an 8-input, 8-output network gets to 64),
`mlp_p120` (127 parameters, for `vqc_lin`) and RFF, a classical model built from the same sine and cosine
frequencies the circuit can express. An MLP size ladder (59 to 3,000 parameters) places the circuits on a
classical size scale. Logistic regression, a large MLP (2 × 256), XGBoost and Random Forest, on the top 8 and on
all 35 features, show how far the best classical models are. The circuits are simulated exactly; each is also
scored with 1,024 measurement shots at test time (E5).

**Training.** Every model in the comparisons and on the ladder trains on the same sample: up to N = 5,000
records per attack type (D11; 7 small types have fewer, 701–3,416), with class weights proportional to
1/√(family size). Each model gets the same budget: 12 pre-committed settings per fold, the best chosen on that
fold's validation block, with early stopping on a fixed validation sample. Each final model scores its test
block once. Every main setting runs on 5 folds × 3 seeds; the six side checks (section 3) ran on 5 folds with
seed 0 only.

**Deciding metric and test.** 8-class macro-F1 and 7-class macro-F1 (DDoS and DoS merged, from the same
predictions) decide; everything else is reported. For each comparison, seed scores are averaged within a fold
and the five paired fold differences are tested with the corrected resampled t-test (Nadeau and Bengio, 2003),
which widens the interval because folds share training data; the six p-values are Holm-adjusted at α = 0.05. A
comparison is a *win* or *loss* only if its adjusted p < 0.05, and a win below 0.01 macro-F1 is called
negligible. Detection is reported as attack recall at a fixed false-alarm rate (1% and 0.1% of benign traffic,
threshold set on validation) and as the mean recall over the 33 attack types, so large flood types cannot hide
weak ones.

**Twins.** A test record whose 35 feature values equal a record anywhere in the fold's training block (all
training rows, not only the training sample) is a *twin*; twin status is computed with the DATA-4 feature keys
(`fqml.data.quality.feature_set_keys`). 67.5–73.2% of protocol A
test records have one, depending on the fold (t11). Every score is also given on records without a twin (section 6), since
those measure learning rather than recall.

**Runs.** All runs used one code version per stage (protocol A: commit acf7673; fold 0, seed 0:
903cc56, with an identical E0 runner) on the university cluster (CPU threads per run: 1 for the PyTorch models, 2 for LR, XGBoost and Random Forest,
4 for XGBoost and Random Forest at 50,000 rows per type), logged to one result
file each; every table is generated from those files by script.

**Changes after pre-registration** (`docs/PREREG_E0.md` §7):

| Date | Change | Status |
|---|---|---|
| 1 Dec 2026 | The t-test's training-size term is the fold's training block, not the training sample (r ≈ 1/3, not ≈ 62); with the sample the test could never declare a result with five folds | approved, merged with #59 (9 Dec) |
| 3 Dec 2026 | Protocol B sensitivity check: the six core models without `Tot sum` and `Rate` (section 7) | approved by all four, recorded in #81 |
| 3 Dec 2026 | Protocol C runs only if CICIoMT2024 is ready by 11 Dec; otherwise it moves to Phase 2 | superseded: the date passed; see the 14 and 19 Dec rows |
| 14 Dec 2026 | Protocol C cut-off moved to Wed 16 Dec 12:00 | superseded: the date passed with #101 open |
| 19 Dec 2026 | **Amendment made after protocol C scoring began:** cut-off Wed 23 Dec 2026, 12:00 Cairo time (UTC+2); C is in the report if #101 is merged and all 90 C runs are finished, whatever the scores; the "C-features" fallback is not used and DATA-9 is deferred | recorded: approved by Kareem, Sheghaf and Ganna on #102 (author Nouran), merged 22 Dec |
| 24 Dec 2026 | **Made after protocol C scoring began:** under C, n_test in the variance term counts the CICIoMT2024 test rows of the five shared families only (not MQTT), and n_train is the training block of the scored protocol A run | approved by all four, merged with #119 (30 Dec) |
| 3 Dec 2026 | Below the smallest ladder model, the size reads "below `mlp_p64` (59 parameters)" (wording only) | approved by all four in #73 |
| 31 Dec 2026 | Pass limits of the feature check between the two datasets (DATA-9, `docs/specs/DATA-9.md`), written after protocol C was scored. No E0 result changes | proposed in #132, needs the approval of all four |

Two facts found after the final version change no rule: `mlp_p64` has 59 parameters, not 64, and `mlp_p120` and
`mlp_p128` are the same 127-parameter network (both are kept, as pre-registered; see section 3).

## 2. VQC against MatchedMLP, RFF and the entanglement control

**Table 1.** Mean paired difference (model − rival), test macro-F1, [95% interval]. Holm-adjusted p and the
outcome under A only; B and C are reported beside A and cannot create or remove a win. Column C uses the same
calculation.

| # | Comparison | Task | A: mean [95%] | A: p (Holm) | A: outcome | B: mean [95%] | C: mean [95%] |
|---|---|---|---|---|---|---|---|
| 1 | `vqc` vs `mlp_p64` | 8-class | −0.0079 [−0.0590, 0.0431] | 1.0 | no detectable difference | 0.0212 [−0.0741, 0.1166] | −0.0383 [−0.1435, 0.0668] |
| 2 | `vqc` vs `mlp_p64` | 7-class | −0.0028 [−0.0566, 0.0510] | 1.0 | no detectable difference | 0.0062 [−0.1027, 0.1151] | −0.0288 [−0.1683, 0.1108] |
| 3 | `vqc` vs RFF | 8-class | −0.0692 [−0.1137, −0.0248] | 0.0744 | no detectable difference | 0.0118 [−0.1174, 0.1411] | −0.0864 [−0.1703, −0.0026] |
| 4 | `vqc` vs RFF | 7-class | −0.0600 [−0.1103, −0.0097] | 0.1477 | no detectable difference | −0.0264 [−0.1373, 0.0845] | −0.0865 [−0.1787, 0.0056] |
| 5 | `vqc_lin` vs `vqc_noent` | 8-class | −0.0003 [−0.0250, 0.0243] | 1.0 | no detectable difference | 0.0156 [−0.0816, 0.1128] | −0.0327 [−0.0840, 0.0185] |
| 6 | `vqc_lin` vs `vqc_noent` | 7-class | −0.0017 [−0.0263, 0.0229] | 1.0 | no detectable difference | 0.0114 [−0.1055, 0.1283] | −0.0460 [−0.1219, 0.0300] |
| – | `vqc_lin` vs `mlp_p120` (extra) | 8-class | −0.0074 [−0.0317, 0.0168] | 0.4414 (unadjusted) | – | 0.0409 [−0.0526, 0.1343] | −0.0598 [−0.1542, 0.0345] |
| – | `vqc_lin` vs `mlp_p120` (extra) | 7-class | −0.0046 [−0.0271, 0.0179] | 0.5987 (unadjusted) | – | 0.0368 [−0.0772, 0.1508] | −0.0800 [−0.2150, 0.0550] |

Variance term r = n_test / n_train = 0.3334 under A and 0.3977 under B (PREREG_E0 §3, rule 2). Under C, n_train
is the training block of the scored protocol A run and n_test counts the CICIoMT2024 test rows of the five shared
families only, not MQTT (PREREG_E0 §7, row of 24 Dec, made after protocol C scoring began; #119); r = 0.3011.
Every C fold scores the same CICIoMT2024 rows, so column C shows how the five protocol A models vary on one dataset,
not the uncertainty from sampling its rows.

Figure: `c2_comparisons.png` (mean difference with 95% and Bonferroni 99.17% intervals, protocol A).

**Table 1a.** 8-class macro-F1 of the compared models, mean ± sd over folds (seeds averaged within a fold).

| Model | Parameters | A | B |
|---|---|---|---|
| `vqc` | 64 | 0.426 ± 0.009 | 0.288 ± 0.065 |
| `mlp_p64` | 59 | 0.434 ± 0.030 | 0.267 ± 0.085 |
| RFF | – | 0.495 ± 0.023 | 0.276 ± 0.104 |
| `vqc_lin` | 120 | 0.465 ± 0.028 | 0.307 ± 0.082 |
| `vqc_noent` | 120 | 0.465 ± 0.034 | 0.292 ± 0.056 |
| `mlp_p120` | 127 | 0.472 ± 0.026 | 0.267 ± 0.092 |
| `mlp_p128` (same network as `mlp_p120`) | 127 | 0.460 ± 0.031 | – |

**Protocol A.** None of the six comparisons is a win or a loss, so comparisons 1–4 fall in the last row of
PREREG_E0 §5: **negative result: under leakage-free testing the VQC shows no advantage over classical models of
equal size or of its own function class.** The VQC's mean is below its rival in all four. Against `mlp_p64` the
difference is −0.0079 (8-class) and −0.0028 (7-class), both smaller than the gap between `mlp_p120` and `mlp_p128`,
the same 127-parameter network tuned twice (0.472 against 0.460): within tuning noise. Against RFF, a classical
model built from the same sine and cosine frequencies the circuit can express, the VQC is clearly lower (−0.0692
8-class, −0.0600 7-class); the 95% intervals exclude zero and the unadjusted p-values are 0.0124 and 0.0295, but
after the Holm adjustment over the six comparisons they are 0.0744 and 0.1477, and the Bonferroni intervals reach
zero, so by the pre-registered rule these are not losses either. **Entanglement: no detectable effect.**
`vqc_lin` and `vqc_noent` differ by −0.0003 (8-class) and −0.0017 (7-class), with intervals of about ±0.025 and
Holm-adjusted p = 1.0. In the extra comparison, `vqc_lin` is 0.0074 below its same-size classical twin `mlp_p120`
(unadjusted p = 0.44).

**Protocol B.** On unseen attack types every model loses a third to nearly half of its protocol A macro-F1 (B:
0.27–0.31), and the spread over folds grows (sd 0.056–0.104, against 0.009–0.034 under A). The means reverse
order: `vqc` (0.288) is above `mlp_p64` (0.267) and RFF (0.276), but by a third of one fold's sd or less. Under B
all six comparisons and the extra one show no detectable difference, with 95% intervals about ±0.1 wide: protocol B
neither supports nor contradicts the protocol A result.

Detection of unseen types is where the circuit with the local readout is weakest. Unseen types detected at 1% FPR
are 0.701 ± 0.397 for `vqc`, against 0.917–0.982 for the other five core models. The spread comes from two folds:
measured as attack recall on the protocol B test block (whose attack rows are at least 99.9% held-out types in
every fold), `vqc` catches 0.417, 0.141, 0.980, 0.978 and 0.986 of attack rows, and in fold 1 two of the three seeds
catch 0.003 while the third catches 0.416. `vqc_lin` drops in the same fold 0 (0.731) but not in fold 1 (0.962).
Fold 0 holds out, among others, the DDoS RSTFIN, ICMP and HTTP floods, the DoS UDP flood and Mirai greeth;
fold 1 holds out the DDoS SlowLoris, SynonymousIP and UDP floods, the DoS TCP flood and Mirai udpplain. A
re-scoring of all 30 `vqc` and `vqc_lin` protocol B models (Slurm array 4003, 14 Dec) recomputed every 1% threshold
exactly as stored and found the highest test score above the threshold in every run, so the low recall is not a
score ceiling: most held-out attack rows simply score below a threshold that benign validation traffic sets. The
threshold-free ROC-AUC says the same: `vqc` 0.938 ± 0.087 under B, against 0.982–0.994 for the other core models.

**Protocol C (CICIoMT2024), reported under the 19 Dec amendment.** The protocol A models of the six core models were
scored on CICIoMT2024, on the five families both datasets share (Benign, DDoS, DoS, Recon, Spoofing), with each
fold's CICIoT2023 inputs and thresholds; nothing was trained, tuned or fitted on CICIoMT2024. The 19 Dec amendment
(PREREG_E0 §7, written after scoring had begun) puts C in this report if #101 was merged and all 90 runs were
finished by Wed 23 Dec 2026, 12:00 Cairo time (UTC+2). All 90 runs finished on 19 Dec and #101 was merged on
22 Dec, so C is reported beside protocol A; it cannot create or change a win. The "C-features" fallback was not used (DATA-9 has
no agreed thresholds, and choosing features after the C scores were seen would not be a pre-specified choice), so C
uses each fold's protocol A top 8 as stored.

**Table 1b.** Protocol C, mean ± sd over folds. Macro-F1 over the five shared families. Recall and false-alarm rate
are at the threshold set for 1% false alarms on CICIoT2023 validation benign rows, applied unchanged.

| Model | 8-class macro-F1 | ROC-AUC | Attack recall at the CICIoT2023 "1%" threshold | False-alarm rate reached at that threshold |
|---|---|---|---|---|
| `vqc` | 0.051 ± 0.039 | 0.720 ± 0.082 | 0.305 ± 0.175 | 12.98% ± 21.92 |
| `vqc_lin` | 0.041 ± 0.015 | 0.670 ± 0.197 | 0.384 ± 0.266 | 10.84% ± 10.73 |
| `vqc_noent` | 0.074 ± 0.027 | 0.811 ± 0.156 | 0.834 ± 0.088 | 39.77% ± 48.56 |
| `mlp_p64` | 0.089 ± 0.041 | 0.840 ± 0.126 | 0.520 ± 0.101 | 9.30% ± 12.69 |
| `mlp_p120` | 0.101 ± 0.051 | 0.832 ± 0.124 | 0.724 ± 0.159 | 29.36% ± 26.25 |
| RFF | 0.137 ± 0.034 | 0.529 ± 0.253 | 0.691 ± 0.187 | 52.74% ± 38.81 |

At the CICIoT2023 0.1% threshold (PREREG_E0 §2), recall and the false-alarm rate reached on CICIoMT2024 are:

| Model | Attack recall at the CICIoT2023 "0.1%" threshold | False-alarm rate reached at that threshold |
|---|---|---|
| `vqc` | 0.150 ± 0.080 | 2.2% ± 1.5 |
| `vqc_lin` | 0.151 ± 0.156 | 6.2% ± 8.5 |
| `vqc_noent` | 0.677 ± 0.104 | 27.6% ± 38.3 |
| `mlp_p64` | 0.157 ± 0.115 | 0.1% ± 0.1 |
| `mlp_p120` | 0.567 ± 0.217 | 16.1% ± 20.7 |
| RFF | 0.292 ± 0.069 | 22.9% ± 31.8 |

Only `mlp_p64` stays near the intended 0.1%.

Family classification does not carry over to the second campaign: 8-class macro-F1 falls from 0.43–0.50 under A
to 0.04–0.14 for every model. The CICIoT2023 thresholds do not carry over either: the threshold set for 1% false
alarms on CICIoT2023 validation traffic gives 9–53% false alarms on CICIoMT2024 benign traffic, with a spread over
folds from about 0.7 to 1.7 times the mean, so the recall in Table 1b is not recall at 1% FPR and is read only beside the
false-alarm rate it costs: the three models that catch the most attacks also raise the most false alarms
(`vqc_noent` 0.834 at 39.77%, `mlp_p120` 0.724 at 29.36%, RFF 0.691 at 52.74%). ROC-AUC,
which needs no threshold, falls from 0.987–0.994 under A to 0.53–0.84. The models also rank differently on the two
measures (RFF has the highest macro-F1 and the lowest ROC-AUC), so C supports no ordering of the models. `vqc` and
`vqc_lin` have the two lowest macro-F1 scores. None of the six comparisons under C shows a detectable difference after the
Holm adjustment (smallest adjusted p = 0.2751, `vqc` against RFF on 8 classes), and C decides nothing.

**Shots (E5).** With 1,024 shots at test time, `vqc` 8-class macro-F1 is 0.3883 against 0.4256 exact (A), and its
attack recall at 1% FPR falls from 0.9498 to 0.8215; the two circuits with a linear readout barely move (`vqc_lin`
0.4423 against 0.4647, `vqc_noent` 0.4621 against 0.4650). Under B the picture is the same (`vqc` 0.2545 against
0.2880). Shot scores are not used in Table 1. Trained with 1,024 shots (the E5 shot-trained subset, protocol A,
seed 0, 5 folds), `vqc` reaches 0.4043 and `vqc_lin` 0.4543, against 0.4443 and 0.4754 for the same folds and seed
trained exactly (t6).

## 3. Classical-equivalent size

**Table 2.** MLP parameter count at which the isotonic ladder curve reaches each VQC's score (protocol A, median
and range over 5 folds; PREREG_E0 §4).

| Model | Parameters | 8-class: median (range) | 7-class: median (range) |
|---|---|---|---|
| `vqc` | 64 | below `mlp_p64` (59 parameters) (below 59 – 102) | below `mlp_p64` (59 parameters) (below 59 – 116) |
| `vqc_lin` | 120 | 130 (104–195) | 121 (106–219) |
| `vqc_noent` | 120 | 111 (99–208) | 127 (111–249) |

Per fold, 8-class: `vqc` 102, below 59, below 59, below 59, 75; `vqc_lin` 136, 130, 195, 107, 104; `vqc_noent` 110,
99, 158, 208, 111.

Figure: `c1_score_vs_size.png` (ladder, VQCs, RFF, best tree, DATA-4 ceiling). `mlp_p120` and `mlp_p128` build
the same 127-parameter network; their scores are averaged on the curve. A score below the smallest rung reads
"below `mlp_p64` (59 parameters)"; above the largest, "> 3000".

The ladder's 8-class macro-F1 (protocol A, mean ± sd over folds) is 0.434 ± 0.030 at 59 parameters, 0.472 ± 0.026
and 0.460 ± 0.031 for the two 127-parameter networks, 0.485 ± 0.023 at 256, 0.496 ± 0.022 at 512, 0.506 ± 0.019
at 1,000 and 0.517 ± 0.016 at 3,000. Fifty times more parameters buy about 0.08 macro-F1, so on this task a
small model's score depends weakly on its size, and a size read off this flat curve moves a lot for a small change
in score. The 64-parameter `vqc` is worth less than the smallest classical network: in three of five folds its score
is below `mlp_p64` (59 parameters), and in the other two it reads 75 and 102. The two 120-parameter circuits sit
near their own size (medians 111–130 parameters on 8 and 7 classes), with ranges up to about 200–250 because the
curve is flat there.

**Side checks (D11 part 2; seed 0, 5 folds, against the main setting on the same folds and seed, t6).** More
circuit depth does not help: `vqc` 8-class macro-F1 is 0.4443 with 3 layers, 0.4291 with 4 and 0.3860 with 2, and
its attack recall at 1% FPR falls from 0.970 to 0.795 (4 layers) and 0.626 (2 layers). More data does not change
the ranking: at N = 20,000 rows per attack type `vqc` scores 0.4231 (−0.0212) and `mlp_p64` 0.4254 (−0.0229), so
`mlp_p64` stays slightly ahead, as at N = 5,000 (0.4483 against 0.4443). The reference models gain 0.035–0.038 from
50,000 rows (XGBoost, Random Forest, the large MLP on the top 8) and logistic regression 0.016.

## 4. Gap to XGBoost and the best classical models

**Table 3.** Protocol A, mean ± sd over folds. Description only, no test (PREREG_E0 §4). "Best classical" is the
best tree model (XGBoost or Random Forest, top 8 or all 35 features, N = 5,000 or 50,000) on that metric.

| Metric | `vqc` | `mlp_p64` | RFF | XGBoost top 8, 5k | XGBoost all 35, 50k | Best classical (which) | Gap best − `vqc` |
|---|---|---|---|---|---|---|---|
| 8-class macro-F1 | 0.426 ± 0.009 | 0.434 ± 0.030 | 0.495 ± 0.023 | 0.552 ± 0.026 | 0.633 ± 0.053 | 0.6348 (RF, all 35, 50k) | 0.2091 |
| 7-class macro-F1 | 0.465 ± 0.011 | 0.468 ± 0.031 | 0.525 ± 0.023 | 0.585 ± 0.024 | 0.670 ± 0.047 | 0.6704 (XGBoost, all 35, 50k) | 0.2051 |
| ROC-AUC | 0.987 ± 0.002 | 0.992 ± 0.002 | 0.994 ± 0.001 | 0.996 ± 0.001 | 0.997 ± 0.001 | 0.9974 (XGBoost, all 35, 50k) | 0.0101 |
| Attack recall, 1% FPR | 0.950 ± 0.024 | 0.978 ± 0.001 | 0.976 ± 0.004 | 0.983 ± 0.002 | 0.984 ± 0.006 | 0.9849 (XGBoost, all 35, 5k) | 0.0351 |
| Attack recall, 0.1% FPR¹ | 0.670 ± 0.255 | 0.868 ± 0.113 | 0.961 ± 0.007 | 0.980 ± 0.001 | 0.978 ± 0.014 | 0.9808 (RF, top 8, 50k) | 0.3107 |
| Mean detection over types, 1% FPR | 0.565 ± 0.020 | 0.628 ± 0.012 | 0.646 ± 0.019 | 0.693 ± 0.022 | 0.725 ± 0.046 | 0.7255 (XGBoost, all 35, 50k) | 0.1608 |
| Ceiling (identical rows, DATA-4) | 0.955 / 0.997 (8 / 7-class) | | | | | | |

The gap is large where the task is to name the attack family (0.21 on 8 and on 7 classes) and small where it is
only to raise an alarm at 1% false alarms (ROC-AUC 0.01, recall 0.035). It opens again at stricter alarm levels and
for weaker attack types: at 0.1% FPR the VQC catches 0.670 ± 0.255 of attacks against 0.961–0.981 for RFF and the
tree settings (all but one; see note 1), and its mean detection over the 33 types is 0.565, against 0.628–0.725 for
the classical models in Table 3, so it misses more of the smaller attack types (section 5 shows which). On 8 classes the best tree scores about one and a half times the VQC's macro-F1 (0.635
against 0.426), and even the best tree is far from the 0.955 that identical rows allow. Part of that gap is the trees' extra inputs and data:
with the VQC's own budget (top 8, N = 5,000), XGBoost reaches 0.552 ± 0.026 and Random Forest 0.548 ± 0.024, still
about 0.12 above the VQC; adding all 35 features and ten times more rows lifts them to 0.633 and 0.635. Among the
other reference models, logistic regression on the top 8 (0.436 ± 0.025) scores like `mlp_p64`, and the large MLP
(2 × 256) reaches 0.520 ± 0.018 on the top 8 and 0.606 ± 0.027 on all 35 features at 50k. As an alarm, every model
ranks attacks above benign traffic well (ROC-AUC 0.987–0.997), and the VQC catches 0.950 of attack rows at the 1%
threshold against 0.976–0.985 for the classical models in Table 3; it is the lowest of the protocol A main settings
on both. Three `vqc` side checks (seed 0) are lower still: 2 layers (ROC-AUC 0.942, recall 0.626), 4 layers
(0.976, 0.795) and N = 20,000 (0.984, 0.931).

Under B (unseen attack types; only the six core models were run, so there is no XGBoost row): unseen types
detected at 1% FPR, `vqc` 0.701 ± 0.397 and `mlp_p64` 0.981 ± 0.016 (section 2); right family (8-class) 0.679 ±
0.274 and 0.491 ± 0.268. Of the unseen rows, the three circuits put more in the right family than the three
classical core models (0.565–0.679 against 0.404–0.491; 7-class 0.895–0.946 against 0.827–0.860), with spreads
over folds of about 0.2–0.3; this is a description, not a tested difference.

¹ See the Random Forest note under Limitations.

## 5. Attack types that fail

**Table 4.** Per family, test F1 (protocol A, mean ± sd over folds), and the types with the lowest detection at 1% FPR.
XGBoost is the setting chosen on validation: all 35 features, N = 50,000 (t9).

| Family | `vqc` F1 | `mlp_p64` F1 | XGBoost F1 | Lowest-detected types (`vqc` / XGBoost) |
|---|---|---|---|---|
| Benign | 0.298 ± 0.022 | 0.341 ± 0.098 | 0.767 ± 0.077 | – |
| DDoS | 0.787 ± 0.058 | 0.816 ± 0.019 | 0.848 ± 0.017 | HTTP_Flood 0.843 / SlowLoris 0.986 |
| DoS | 0.358 ± 0.041 | 0.375 ± 0.049 | 0.518 ± 0.090 | HTTP_Flood 0.846 / UDP_Flood 0.976 |
| Recon | 0.484 ± 0.020 | 0.513 ± 0.043 | 0.717 ± 0.045 | HostDiscovery 0.010 / PingSweep 0.143 |
| Web | 0.034 ± 0.006 | 0.031 ± 0.003 | 0.224 ± 0.040 | SqlInjection 0.016 / SqlInjection 0.190 |
| BruteForce | 0.013 ± 0.006 | 0.002 ± 0.002 | 0.219 ± 0.089 | DictionaryBruteForce 0.020 / DictionaryBruteForce 0.298 |
| Spoofing | 0.442 ± 0.067 | 0.405 ± 0.100 | 0.822 ± 0.129 | DNS_Spoofing 0.083 / MITM-ArpSpoofing 0.618 |
| Mirai | 0.988 ± 0.003 | 0.985 ± 0.007 | 0.948 ± 0.108 | greip_flood 0.990 / greeth_flood 0.999 |

Share of DDoS rows predicted as DoS: 0.249 for `vqc`, 0.215 for `mlp_p64` and 0.216 for XGBoost. Share of DoS rows
predicted as DDoS: 0.523, 0.541 and 0.277.

The failures are largely those Checkpoint 1 pointed to. DoS is confused with DDoS: the two small models send more than
half of the DoS rows to DDoS, XGBoost just over a quarter. The low-volume families Web and BruteForce are almost lost by
the two small models (F1 0.034 or less) and stay the weakest for XGBoost too (0.22). Mirai is not a failure: F1 is about
0.95 or more for all three. In family F1, the VQC and `mlp_p64` are weak on the same families, within 0.05 of each other
in each.

At the 1% alarm level both small models detect almost none of the weakest types (`vqc`: HostDiscovery 0.010, SqlInjection
0.016, DictionaryBruteForce 0.020; `mlp_p64`: VulnerabilityScan 0.059, SqlInjection 0.031, DictionaryBruteForce 0.048),
and XGBoost's weakest are low as well (0.143, 0.190 and 0.298). Of the three, only `vqc` also misses about 15% of the
HTTP floods (DDoS 0.843, DoS 0.846), while the lowest DDoS and DoS types are at 0.998 or more for `mlp_p64` and 0.976 or
more for XGBoost. This is a description, not a tested difference.

## 6. Scores with and without twins

A twin is a test row whose 35 feature values equal a row in the fold's training block. 67.5–73.2% of
protocol A test rows have a twin, depending on the fold (t11). Scores on rows without a twin measure
what a model learned rather than recalled.

**Table 5.** 8-class macro-F1, protocol A, mean ± sd over folds.

| Model | All test rows | No twin | Conflict = 0 |
|---|---|---|---|
| `vqc` | 0.426 ± 0.009 | 0.422 ± 0.014 | 0.435 ± 0.013 |
| `mlp_p64` | 0.434 ± 0.030 | 0.428 ± 0.035 | 0.440 ± 0.032 |
| RFF | 0.495 ± 0.023 | 0.490 ± 0.026 | 0.505 ± 0.023 |
| `vqc_lin` / `vqc_noent` | 0.465 ± 0.028 / 0.465 ± 0.034 | 0.458 ± 0.028 / 0.462 ± 0.031 | 0.472 ± 0.029 / 0.472 ± 0.030 |
| XGBoost (all 35, 50k; chosen on validation) | 0.633 ± 0.053 | 0.627 ± 0.060 | 0.644 ± 0.050 |

On rows without a twin every model loses less than 0.01, and the order in Table 1 stays the same: `vqc` below
`mlp_p64` (0.422 against 0.428) and RFF (0.490), and `vqc_lin` and `vqc_noent` within 0.004 of each other. No paired
test was run on these subsets, so this is a description (7-class in the appendix).

Protocol C has no no-twin scores in this report. Its twin is a CICIoMT2024 row equal on the 35 features to a
CICIoT2023 training row of the scored model's fold (DATA-8b §6); the runner's protocol C path does not mark these
rows yet, so every protocol C score is on all test rows. The cross-dataset twin share is not measured (the script is on `main`, #104, but has not been run on the real data).

## 7. Limitations

- **The result is negative, and E0 says so plainly.** Under protocol A no comparison is a win or a loss, and the
  VQC's mean is below its rival in all four comparisons with `mlp_p64` and RFF; RFF, a classical model of the
  circuit's own frequency spectrum, scores 0.069 higher, and the best tree 0.21 higher (sections 2 and 4). Five
  folds give wide intervals (about ±0.05 against `mlp_p64`), so E0 can rule out a large VQC advantage but cannot
  rule out a small difference either way. Under the stop rule (PREREG_E0 §5) a negative result is final for E0:
  the VQC was not re-tuned, re-designed or given a larger budget.
- **Protocol B with the top 8 may lean on two window-correlated features, `Tot sum` and `Rate`.** Both are kept,
  because neither meets the shortcut rule written before the check (D9, 3 Dec). The check behind that decision is
  why a protocol B sensitivity check was added (PREREG_E0 §7).
  *Fold 0, validation, decision check (not an E0 result):* with XGBoost on the top 8, unseen-type detection at
  1% FPR was 0.974, 0.787 without `Tot sum`, and 0.492 without both. With all 35 features it did not fall.
  **Evidence (sensitivity check, protocol B, 5 folds × 3 seeds, top 8 re-chosen without `Tot sum` and `Rate`,
  approved by all four in #81; t8):** unseen types detected at 1% FPR, main B → without the two features: `vqc`
  0.7008 → 0.4157, `vqc_lin` 0.9310 → 0.9258, `vqc_noent` 0.9816 → 0.8589, `mlp_p64` 0.9810 → 0.8915, `mlp_p120`
  0.9734 → 0.9231, RFF 0.9168 → 0.8412; at 0.1% FPR every model loses 0.05–0.19; 8-class macro-F1: `vqc` 0.2880 →
  0.2158, `vqc_lin` 0.3074 → 0.2741, `vqc_noent` 0.2918 → 0.2794, `mlp_p64` 0.2668 → 0.2351, `mlp_p120` 0.2665 →
  0.2552, RFF 0.2762 → 0.2720. The table script reports this check per model only, so no paired comparison was run
  on it. Every core model detects fewer unseen attacks without the two features, so part of each model's protocol B
  detection rests on them: the classical models lose 0.05–0.09 at 1% FPR, `vqc_noent` 0.12 and `vqc` 0.29, while
  `vqc_lin` barely moves (−0.005). Without them the spread over folds also grows for four of the six models
  (attack-recall sd 0.135–0.289 for `vqc_noent`, `mlp_p64`, `mlp_p120` and RFF, against 0.014–0.080 with them;
  results summary). This check is reported beside the main protocol B results and never replaces
  them.
- **One dataset decides.** All decisions rest on CICIoT2023. Protocol C is reported under the 19 Dec amendment
  (section 2), which was written after its scoring had begun, and it cannot create or change a win. It
  rests on protocol A's top 8 without the DATA-9 feature check, its inclusion rule was set after scoring began, its
  runs used #101's code at 566e691 (before the manifest checks added in review, which the committed manifest
  passes), and its scores are on all test rows (no cross-dataset twins marked). The CICIoT2023 thresholds reach
  9–53% false alarms on CICIoMT2024, so its detection numbers are not comparable with A or B.
- **The VQC's protocol B detection is unstable.** Its attack recall at the 1% threshold ranges from 0.003 to 0.989
  over the 15 protocol B runs, and in fold 1 the seed alone moves it from 0.003 to 0.416 (section 2). A single
  protocol B run of `vqc` says little; only the mean over folds and seeds is a result, and its sd (0.397) is as
  large as the effects one would want to measure.
- **Simulation, not hardware.** The circuits are simulated exactly. Shot scores (section 2) show the effect of a
  finite number of measurements; hardware noise is tested in a later phase.
- **Small training sample, by design.** N = 5,000 per type keeps every compared model on the same data. Whether
  the ranking depends on N is tested, not assumed: `vqc` and `mlp_p64` were retrained at N = 20,000 (seed 0); both
  scored about 0.02 lower and kept the same order, `mlp_p64` slightly ahead at both sizes (section 3). Seven attack types have fewer than
  5,000 training records in every fold (701–3,416), so their per-type detection rests on fewer examples.
- **Thresholds are set on validation.** The false-alarm rate reached on test differs from the 1% target: under
  protocol A its mean over folds is 0.91–1.15% for every main setting (sd over folds up to 0.67 points; the side
  checks reach 0.82% for `vqc` with 4 layers and 1.54 ± 1.34% for `vqc` with 2 layers), and
  under B 0.88–1.12% for the core models, so recall at 1% FPR is comparable across models under A and B. Per run,
  the achieved rates are in `results/results_log.csv` (columns `all_fpr_reached_fpr_1pct` and
  `all_fpr_reached_fpr_0.1pct`). Under C the same thresholds miss badly (section 2).
- **Variation between runs.** A model's 8-class macro-F1 varies over folds (sd of the seed means 0.009 for `vqc` to
  0.053 for XGBoost on all 35 features at 50k under A; 0.056–0.104 for the core models under B), so only means over
  folds and seeds are results, never a single run.
- **Side checks rest on one seed.** The depth (2 and 4 layers), N = 20,000 and shot-trained checks ran with seed 0
  only (one run per fold), so they show direction, not a tested difference.

**Random Forest at 0.1% FPR.** Random Forest on all 35 features at N = 50,000 detects 0.775 ± 0.434 of attacks at
0.1% FPR, against 0.963–0.981 for the other Random Forest and XGBoost settings. A spread that large over five
folds is what one fold at or near zero and four near 0.97 give; the fold 0, seed 0 run detected none (3 Dec check).
Random Forest scores are coarse (the share of trees voting "attack"), and more than 0.1% of benign validation
records receive the top score 1.0. The threshold for 0.1% FPR is therefore exactly 1.0, and since an alarm needs
a score above the threshold, no record can raise one. The rule was fixed before the runs and is kept (team
decision, 3 Dec); these cells are shown as they are. The same tie appears outside E0, in the PRIV-4 privacy pilot:
`mlp_p3000` trained with DP-SGD at ε = 1 has a 1% threshold of exactly 1.0 in 4 of its 5 seeds and detects
nothing there, although its ROC-AUC is still 0.971. That result is reported with PRIV-4 (#69), not here.

---
*Tables generated by `scripts/make_e0_tables.py` from `results/results_log.csv` (SHA-256 `45e8d2032b1d9d0e…`, 705
runs) at commit 8d83133 on 29 Dec. Full tables: `results/e0_tables_2026-12-29/E0_tables.md` (#127). The nine protocol
A and B tables that existed on 12 Dec are identical in both builds. The protocol B per-run recalls and the array 4003
re-scoring: `docs/results_summary_2026-12-22.md` (on `main`, commit 59065bb).*
