# EVASION pre-registration: how much detection the Phase 1 models lose when attack traffic is changed

| | |
|---|---|
| **Task** | EVASION, extra security task of the Phase 2 plan ("attacks on the IDS at detection time") |
| **Author** | Ganna (security) |
| **Reviewers** | Nouran, Kareem, Sheghaf (all four approve and this file is merged before any evasion run) |
| **Version** | Draft 2, 31 Dec 2026 (draft 1: 31 Dec, #133 first push). Values marked **proposed** stay proposals until the team's decision is written into §8 with its date; open items are in §8. Later changes go in §9 |
| **Depends on** | `docs/PREREG_E0.md` (models, 1% FPR rule, subsets), `docs/specs/DATA-6_preprocessing.md` (inputs), `docs/PREREG_E6.md` (format and one-job rule), `docs/THREAT_MODEL.md` and `docs/SCOPE.md` (both list evasion as out of scope today; Sheghaf's Phase 2 plan PR moves it in, and this file is merged after it) |

## 0. Purpose

EVASION answers one question:

> If an attacker changes their own attack traffic step by step (bigger packets, slower sending) until the detector misses it, how much detection do the Phase 1 quantum model and a classical model of the same size lose at 1% false alarms, and what does the attacker have to give up to get there?

This file fixes, before any evasion run, who the attacker is and what they may change, how the search works, which models and rows are used, how the loss and the attacker's cost are measured, and what is concluded in each case. A large loss, a small loss and no difference between the two models are all valid results. EVASION does not test whether the quantum model is "more robust" in general: it measures two fixed models, on one dataset, against one attacker, and says so.

No model is trained. The models are the saved Phase 1 E0 models; nothing is tuned on adversarial rows.

Any change after this file is merged is recorded in §9 with its date and reason, and the EVASION report lists every change.

## 1. Attacker

- **Knows:** the 35 feature names, the fold's fitted preprocessing (DATA-6), and the allowed changes of §2. Does **not** know the weights or architecture.
- **Can do:** query the detector on a changed version of one of its own attack records and get back the attack score (1 − P(Benign)). Black-box, score only, **no gradients**, the same for every model. This is the same attacker for the quantum and the classical model, so the comparison is fair, and it needs nothing quantum-specific.
- **Query limit:** at most **Q = 200 queries per row** (proposed). The search stops at the first query whose score is not above the 1% FPR threshold (§4), or at Q.
- **Goal:** the record is **evaded**: its attack score is **not above** the model's fixed 1% FPR threshold. A row is **detected** if its score is **strictly above** the threshold, the same rule as E0 (`fqml/eval/metrics.py`: "an alarm is score > threshold"), so a score exactly equal to the threshold counts as evaded.
- **Cannot do:** change the benign traffic, the threshold, the labels or the model. The thresholds are the ones stored in each run's own E0 result file: `fpr_1pct` (and `fpr_0.1pct`, §5; the script reads the key by name from the result's `thresholds` entry and fails if it is missing), fitted on fold 0 validation benign rows. The search uses these; the final 1,024-shot rescore of the VQC uses the same run's `test_shots` thresholds. Each model and seed uses **its own** thresholds. They are **not refitted** on adversarial rows.
- **Level of the attack:** the attacker changes the **flow-feature record** (the 35 features of CICIoT2023), not packets. This is a limit and is stated in the report (§7): a changed record is not proven to be producible as real traffic.

## 2. Allowed changes ("knobs")

The attacker may use only the knobs below (**proposed**). Each knob is a multiplier on raw feature values, applied **before** DATA-6 preprocessing, so clipping to the training [lo, hi] still applies. A knob has a limit factor `b` (the budget, §3); nothing else is changed. Features not in a knob's group stay as they are.

| Knob | Direction | What it stands for | Features it moves |
|---|---|---|---|
| **K1 packet size** | × s, 1 ≤ s ≤ b | bigger packets (padding) | `Tot size`, `AVG`, `Min`, `Max`, `Tot sum`, `Std` × s; `Variance` × s² |
| **K2 send rate** | ÷ r, 1 ≤ r ≤ b | slower sending | `Rate` ÷ r |
| **K3 both** | K1 and K2 together | both at once | union of the two |

How the groups were chosen (from `docs/specs/DATA-6_preprocessing.md`, `fqml/data/schema.py` and `results/preprocess/ciciot2023_A_f*.json`; **no model score was looked at**):
- The 35 input features are the 37 of cleaner v1 minus `IAT` and `Number`. Only `Rate` is a rate feature among them: `Srate`, `Drate`, `flow_duration`, `Duration` and `Magnitue`, `Radius`, `Covariance`, `Weight` are **not** inputs, so no knob moves them.
- **Consistency.** A window holds 10 packets, or 100 for DDoS, DoS and Mirai (`DATASETS.md`), and `Number` (the window size) is not an input and is not changed. `Tot sum` = sum of the window's packet sizes, `AVG` = `Tot size` = their mean (in the fold 0 fit, `Tot sum` runs 600 to 94,400 and `AVG` 60 to 1,741, so `Tot sum` ≈ `AVG` × window size), `Min` and `Max` are the smallest and largest size, `Std` and `Variance` their spread. Scaling every packet size by s therefore moves all of these together by s (`Variance` by s²) and keeps `Min` ≤ `AVG` ≤ `Max`. They are never moved separately. K2 changes the time between packets and not their number or size, so it moves `Rate` only, and `Tot sum` stays the same.
- **Not moved by either knob:** `Header_Length` (padding adds payload, not headers), `Protocol Type`, `TCP`, `UDP`, `HTTP`, `HTTPS` and the other protocol bits, the flag numbers and the flag counts (`ack_count`, `syn_count`, ...). These define what the attack is; changing them would change the attack, not hide it.
- **What the public sources say about the features** (checked 31 Dec 2026; not the extraction code itself): Neto et al., CICIoT2023, *Sensors* 2023, 23(13), 5941 (preprint version: preprints.org 202305.0443, Table 4) describes `Rate` as "Rate of packet transmission in a flow", `Tot sum` as "Summation of packets lengths in flow", `Min`, `Max`, `AVG` as the minimum, maximum and average packet length, and says the rows are "summarized by a fixed-size packet window" built with DPKT (window 10 packets, 100 for DDoS, DoS and Mirai). **`Header_Length` is described only as "Header Length"; its exact computation could not be confirmed**, and the extraction code is not linked on the dataset page (it lists "source code and description of tools" in the supplementary material, not found). The IoT-PRISM paper (arXiv 2612.10484) adds that each published row averages 10 or 100 *consecutive packets of the whole capture*, not one flow, so a row is not one attacker's flow. Consequences: (1) the definitions above for `Tot sum` ≈ `AVG` × window size and for `Rate` are the paper's wording plus the fold 0 value ranges, not a reading of code; (2) `Header_Length` is kept **unmoved** because its definition is unconfirmed; (3) a change to one row is a change to a window summary, which is a further reason the report calls the result a feature-space result (§7).
- **Size cap (proposed).** s is capped per row so that the largest packet stays at or below an Ethernet MTU of **1,500 bytes**: s ≤ max(1, 1500 / `Max`ᵢ) with `Max`ᵢ the row's original `Max` (the attacker knows its own traffic; for fold 0, where `Max` is not an input, the row's `Max` is still in the record). **Rows already above 1,500** do exist (`Max` has a 99th percentile of 4,410 and `AVG` of 1,741 in the fold 0 fit, so windows can contain packets above 1,500 bytes, for example from segmentation offload in the capture): for them the cap is 1, so **K1 is unavailable on those rows and they can only use K2**; they are **not** removed and not clipped down, and the report gives their number per family. Without the cap the attacker could pad beyond what a normal link carries. Whether to use the cap is for the team to decide; the report runs the capped version as primary (**proposed**) and, if the team agrees, the uncapped one beside it.

**Which of the models' 8 input features each knob reaches** (top 8 from `results/preprocess`, DATA-6 ranking; fold 0 is the primary fold):

| Fold | Top 8 inputs | K1 reaches | K2 reaches | Not reachable by any knob |
|---|---|---|---|---|
| **0** | `Tot sum`, `AVG`, `Header_Length`, `ack_count`, `Rate`, `TCP`, `Min`, `Protocol Type` | `Tot sum`, `AVG`, `Min` (3) | `Rate` (1) | `Header_Length`, `ack_count`, `TCP`, `Protocol Type` (4) |
| 1, 2 | `Tot sum`, `Max`, `AVG`, `Header_Length`, `ack_count`, `Rate`, `TCP`, `ack_flag_number` | `Tot sum`, `Max`, `AVG` (3) | `Rate` (1) | 4 |
| 3 | `Tot sum`, `Max`, `AVG`, `Header_Length`, `ack_count`, `Rate`, `TCP`, `HTTPS` | `Tot sum`, `Max`, `AVG` (3) | `Rate` (1) | 4 |
| 4 | `Tot sum`, `Max`, `AVG`, `Header_Length`, `ack_count`, `Rate`, `TCP`, `Min` | `Tot sum`, `Max`, `AVG`, `Min` (4) | `Rate` (1) | 3 |

So **in every fold, the knobs reach only 4 or 5 of the model's 8 inputs** and the other 3 to 4 stay as the original traffic has them. Two consequences, stated here so they are not read as a result: (1) `Tot sum`, `AVG` and `Min` or `Max` are one signal moved three times (they are near-copies; in fold 0 DATA-6 skipped `Tot size`, `Max` and `ack_flag_number` as duplicates of `AVG`, `AVG` and `ack_count`), so K1 is effectively one real degree of freedom (the packet size) and K2 another (the rate); (2) the 4 untouched inputs (`ack_count`, `TCP` and the protocol and header features) are a floor under evasion: how far the score can fall depends on how much of the model's decision they carry. This is the reason both models are measured, and the report shows it per family. Whether a knob can matter for a family is **not** judged here; only the measurement does.

- **Search.** Greedy coordinate search per row, same for all models: start from the original record; at each step try each knob at the next value of the grid `{1.25, 1.5, 2, 3, 4, 6, 10}` (capped by `b`) and keep the change with the lowest score; stop when evaded, when no change lowers the score, or at Q queries. The 200-query limit counts every scored candidate.

## 3. Budgets

The report gives the **curve** of loss against budget, with `b ∈ {1.5, 2, 4, 10}` (**proposed**: from mild padding to a tenfold slowdown). **Primary budget: b = 4** (**proposed**), chosen now and not after seeing the curve.

**What the attacker gives up** (the cost), per row, from the factors the search ended on:
- the packet-size factor s and the rate factor r;
- the **attack-rate share kept** = 1 / r (an attacker 4× slower delivers a quarter of the packets per second); a flood that has to be 10× slower is a much weaker flood;
- the cost is reported for evaded rows only, as median and quartiles, per family. The report states in words which families lose their effect at the factors that evade them (for example a DDoS at 1/10 of its rate), because that is the answer to "was evasion free?". This reading is descriptive: it cannot change §6.

## 4. Models, folds and rows

- **Quantum model:** `vqc` (64 parameters), protocol A, **fold 0**, seeds 0, 1, 2 (the E0 runs `E0-ciciot2023-vqc-c8.top8-A-f0-s{0,1,2}`). Loaded with `fqml.exp.e0.load_saved_model`; weights' SHA-256 recorded.
- **Classical same-size model:** `mlp_p64` (59 parameters, same top-8 inputs, E0's own matched rival), same fold and seeds. `vqc_lin` against `mlp_p120` is reported as an extra pair, not counted in §6 (as in E0 §3).
- **Extra, stretch:** `mlp_large` (70k parameters) and XGBoost on top 8, to show how the loss of a same-size model compares with a big one. Reported only if time allows; never used in §6.
- **Why fold 0, seeds 0–2:** fold 0 is the fold of E6, PRIV-4 and membership inference; three seeds show whether a difference is a model property or one training run. Other folds are **not** run unless the team decides before the first run (§8); a conclusion holds for fold 0 only.
- **Inputs:** fold 0's stored DATA-6 settings (`results/preprocess/`); nothing is refitted.
- **Rows (drawn once).** From the protocol A fold 0 **test** block, attack rows only:
  1. keep one row per distinct 8-feature input (lowest `row_id`), and rows with `conflict == 0`;
  2. for each of the 7 attack families in label-map order, draw `n = 200` rows uniformly without replacement with `numpy.random.default_rng(7)` (**proposed**; fewer if a family has fewer, and the report says which);
  3. commit the list (`row_id`, family, native label, `conflict`, twin flag from `fqml.exp.e0.twin_mask_of_fold`) to `configs/evasion/rows_A_f0.json` with the draw script and the list's SHA-256, **before any search is run**. Never redrawn.
- The same rows go through every model and seed, so differences are paired by row. The subset is not the test block: no score on it is an E0 score.
- **Benign rows:** the thresholds are the clean models' own (`thresholds` of each run's result file, §1; for the 1,024-shot scoring, the shots thresholds `test_shots.metrics.thresholds` of the same run). The false-positive rate on the test block's benign rows is reported before and after for completeness; benign rows are not changed.

## 5. Measures

For each model and seed, on the rows of §4:

- **Clean recall** R0: share of rows scored above the 1% FPR threshold.
- **Adversarial recall** R_b: the same share after the search at budget b. Records the search ended on are scored once, exactly (no shots).
- **Loss** L_b = R0 − R_b (**primary measure, at b = 4**), in percentage points of detection lost at 1% FPR. "Detected" and "evaded" are as defined in §1 (score > threshold, strict).
- **0.1% FPR (reported, outside §6).** R0, R_b and L_b are also given at the 0.1% FPR threshold (`thresholds["fpr_0.1pct"]`), with the same search target of the 1% run (the attacker is **not** run again against the 0.1% threshold). This reading never enters §6.
- **Evasion rate** among rows detected before: share that the search evades at budget b.
- **Per family** R0, R_b and L_b, with 7-class and 8-class (family) breakdown, and the number of rows of each family.
- **No-twin subset** and `conflict == 0` as in E0 §2 (the second is already the filter of §4; the no-twin subset is reported beside the full set).
- **Cost** (§3) and queries used (median, 90th percentile).
- **Shots.** The attacker searches against the **exact** model (shot noise would only add noise to the search). The final adversarial rows are also scored once with 1,024 shots (E5) for the VQC, as in E0, reported beside the exact result and never used in §6.
- **Sanity checks, run first, listed in the report:** (a) at b = 1 (no change) the loss is exactly 0; (b) a **random search** with the same budget and Q (random knob values, no feedback) is run for every model: if random changes already give a loss like the greedy search, the loss is a property of the features, not of the attacker's search; (c) a check that the code gives the same loss on a small row list computed by hand.

## 6. Conclusion rules

Per seed, the paired difference per row is e_i = loss_vqc,i − loss_mlp,i, where loss_i = 1 if the row is detected clean and not after, 0 if the same, −1 if not detected clean and detected after (rare). Each row's e_i is **averaged over seeds 0, 1, 2 first** (as E0 averages seeds within a fold), and **D = mean over rows of that seed-averaged e_i**, at b = 4. The 95% interval is computed **on these seed-averaged values**: resampling rows, 10,000 bootstrap resamples, `numpy.random.default_rng(7)`, percentile method. D and its interval **per seed** are reported next to it as a check on the seed spread, and never used for the conclusion (**proposed**).

Margin δ = 0.05 (**proposed**): five points of detection at 1% FPR.

| 95% interval of D (VQC − MLP loss) | Conclusion stated |
|---|---|
| lower end > δ | The VQC loses **more** detection than the same-size classical model, by more than δ. |
| upper end < −δ | The VQC loses **less** detection than the same-size classical model, by more than δ. |
| interval inside (−δ, δ) | The two models lose about the same under this attacker. |
| Any other interval | Inconclusive at this number of rows. |

**Also, per model:** if R0 − R_4 is below 0.05 for both models, the report states that this attacker does not evade either model at b = 4, and the cost is not discussed. The report gives the loss of each model beside this, at every budget of §3, whatever the outcome. Conclusions hold for **one dataset, one fold, this attacker's knobs and these two model families**; the report does not generalise to other attackers, datasets, models or to real traffic.

## 7. What EVASION does not cover (stated so no result is read as covering it)

White-box gradient attacks and adversarial training; changes at the packet level or in a live network; poisoning (Kareem's task) and the channel (Sheghaf's tasks); a defence against evasion. A defence is Phase 3. A record that evades is a **feature vector**, not proven-realisable traffic; the report says so next to every number.

## 8. Before the first run (filled in this file before it is merged)

| Item | Value | Who |
|---|---|---|
| All four approve this file; Sheghaf's Phase 2 plan PR (adds EVASION to scope, marks the extra hardening as stretch) merged first | **open** | all four, Sheghaf |
| Decision log: a value marked proposed is moved here as "decided, date, who" when the team agrees; until then it stays a proposal | — | all four |
| Margin δ = 0.05, primary budget b = 4, budgets {1.5, 2, 4, 10}, Q = 200, n = 200 per family | proposed; agreed in review | all four |
| Fold 0 only, or more folds | proposed: fold 0 only | all four |
| Feature groups of K1 and K2, the never-changed columns, and which top-8 inputs they reach | **done in this draft (§2)**, without any score; Nouran checks | Ganna, Nouran |
| `Header_Length` and `Rate` definitions | `Rate` from the paper's Table 4; **`Header_Length` not confirmed** (no public extraction code found). Ganna or Nouran may ask the dataset authors; until then `Header_Length` is unmoved | Ganna |
| Size cap s ≤ max(1, 1500 / `Max`ᵢ), rows above 1,500 bytes use K2 only; uncapped run beside it or not | proposed; agreed in review | all four |
| Script `experiments/evasion.py` with tests (b = 1 gives zero loss; hand-computed case; random-search check), merged on `main` through its own PR with a reviewer from another area | **open** | Ganna; reviewer Nouran |
| Row list committed (§4), commit hash | after the script | Ganna |
| Runs start only after the Gate 1 sign-off is recorded and the 27 Jan discussion; results stay internal until then | proposed timing; the team has not agreed | all four |
| Compute: no training; about (families × n × models × seeds × Q) = 7 × 200 × 2 × 3 × 200 = 1.7 million forward passes at most, one batch job on the workstation (needs Nouran's OK for real-data runs, `docs/ACCOUNTS.md` rule) | estimate, to check on a 10-row test | Ganna |

## 9. Changes after this version

| Date | Section | Change | Reason |
|---|---|---|---|
| 31 Dec 2026 | all | First draft, written before any evasion run. **Disclosure:** the E0 scores of `vqc` and `mlp_p64` on fold 0 (clean, exact and 1,024 shots) had been seen; EVASION compares the loss against those models' own clean scores on the same rows, so they enter only as R0 | — |
| 31 Dec 2026 | §1, §2, §5, §6 | (1) thresholds: each run's own stored `fpr_1pct` (search) and `test_shots` thresholds (rescore) named; (2) "detected" = score strictly above, "evaded" = not above, as E0; (3) 0.1% FPR reported beside 1%, outside §6; (4) §6 interval computed on seed-averaged values, per seed beside it; (5) fold 0 `ack_flag_number` skip added; (6) decision log row in §8 | Review of #133 by Nouran and Kareem, before any run |
