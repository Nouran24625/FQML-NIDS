# Attacks and defences in federated intrusion detection — draft (Kareem)

**Status:** draft of sections 1–4 (25 Nov 2026), 5, 6 and 8 (4 Dec 2026), 7 (Sheghaf, 24 Dec 2026). It follows
`docs/thesis/OUTLINE_attacks_defences.md`. Section 7 (the secure channel) is Sheghaf's draft and waits for
Kareem's review.
- **Background and method text** is meant to stay.
- **Section 1's numbers** come from the final runner on DATA-6 inputs, test block, 5 folds × 3 seeds
  (*[finals, DATA-6]*; `results/fed_final/summary/`, `results/FED_FIRST_PASS.md` §0e; 22 Dec 2026).
- **Sections 3–4's numbers** come from the attack grid on DATA-6 inputs, scored once on the test block, 5 folds × 3
  seeds, for the two MLPs of 3,000 and 59 parameters (*[attack grid, DATA-6]*; `results/fed_attacks/summary/`,
  `results/FED_FIRST_PASS.md` §0f; 24 Dec 2026). The grid ran before the Gate 1 sign-off, so its numbers are internal
  until then. The VQC is still running and is added when it finishes. The runs were made before their
  script was committed, so under D14 they are run again from a clean checkout and these numbers are replaced.
- Section 5's numbers are final for D12's purpose: DATA-6 inputs, 5 folds × 3 seeds, protocols A and B,
  validation block (*[D12]*, #75). Section 6 is method only; its results come after Gate 1 (PREREG_MIA). Numbers
  from PR #68 (merged 10 Dec) are marked *[PRIV-3, #68]*.

---

## 1. Why federate an intrusion detector

A network intrusion detector learns what attacks look like from labelled traffic. In practice that traffic is
spread across organisations: a hospital, a factory and an Internet service provider each see the attacks aimed at
them and rarely the others'. Pooling the raw traffic in one place is usually not allowed, because packet headers
reveal which devices exist, who talks to whom and when. **Federated learning** trains one shared model without
moving the data. Each site trains on its own records and sends only model weights; a server combines them into a
global model and sends it back (McMahan et al., 2017).

Federation is worth its cost only if a site ends up detecting something it could not detect alone. We therefore
measure it against two references rather than assuming it helps:
- **Local-only training** (each site alone, FED-7): the lower bound a site has without the federation.
- **Centralised training** (all rows pooled, which the privacy constraint forbids): the upper bound.

The question for each site is how much of the gap between the two the federation closes. The measure is **recall
on attack types that site never held**, scored with the alarm threshold that lets 1% of benign traffic through.

**How sites are simulated.** CICIoT2023 (Neto et al., 2023) has no natural sites, so sites are built from its 33
attack types (FED-3, `fqml/fl/partition.py`):
- **IID:** every site gets a random share of every type. This is the easy case and a sanity reference.
- **Dirichlet (α = 0.5):** label proportions skewed per site, the usual non-IID benchmark (Hsu et al., 2019).
- **Sites:** each of 10 sites holds benign traffic and 8 attack types, every type held somewhere. In fold 0, each
  site misses 25 of the 33 types, and dictionary brute force is held by one site only.
- **Whole-family sites:** each site holds whole attack families (3 of 7), so it never sees 4 families.

**How training is simulated.** Training uses a batched FedAvg loop (decision D3) that trains all sampled clients
of a round at once with vectorised operations. It is checked against the one-client-at-a-time reference on real
traffic: 8 of 8 cases agree to within 1.1e-10, and every experiment repeats the check on its own data before round
1 (Phase 0 amendment 8). Batching therefore changes the running time, never the result.

### 1.1 How it was measured

*[finals, DATA-6]* (all numbers in 1.1 to 1.7)

- **Two models of the same size:** a 59-parameter MLP and the variational quantum classifier (VQC, 64 parameters).
- **Three ways of training,** on the same rows: each site alone, FedAvg over the sites, and pooled (centralised) training.
- **15 runs per setting:** 5 folds × 3 seeds, 180 tasks and 480 result files in all. Every model is scored once on the test
  block, with alarm thresholds set on the validation block.
- **Paired comparisons:** two ways of training are compared run by run, on the same fold and seed. A score counts as higher or
  lower only if the difference exceeds 0.01 for macro-F1 or 0.02 for recall (family identification and detection). These counts
  describe the runs. They are not significance tests, because runs of one fold share their data.
- **Two protocols:** under A, every attack type of the test block also occurs in training. Under B, some types occur in no
  training row of any site.
- **Learning rates** come from E0's tuning on pooled training: per fold under protocol A, the majority choice under B.

The tables and figures are made by `experiments/fed_final_summary.py` and `experiments/fed_final_figures.py`.

### 1.2 What a site gains

This is the main question. For attack types a site never held, under protocol A:

| Model | Split | Right family: FedAvg / site alone | Detected at 1% false alarms: FedAvg / site alone |
|---|---|---|---|
| MLP | Sites | 0.53 / 0.30 (higher in 15 of 15 runs) | 0.60 / 0.56 (higher in 8, lower in 1) |
| MLP | Whole-family sites | 0.39 / 0.00 (15 of 15) | 0.56 / 0.50 (higher in 10, lower in 0) |
| VQC | Sites | 0.56 / 0.33 (15 of 15) | 0.50 / 0.43 (higher in 12, lower in 1) |
| VQC | Whole-family sites | 0.32 / 0.00 (15 of 15) | 0.28 / 0.32 (higher in 7, lower in 7) |

![Attack types a site never held, protocol A: named and noticed by a site alone, FedAvg and pooled training. Bars are means of 15 runs, lines are one standard deviation.](../../results/fed_final/summary/never_held.png)

- **The gain is mainly the ability to name the attack.** It appears in every run and every fold, for both models. A site that
  holds only whole families cannot name the others at all (0.00), because it never saw their labels.
- **The gain in noticing the attack is small** for the MLP (+0.04 to +0.05). A site alone already raises an alarm for about half
  of the types it never held (MLP), without being able to name them. On whole-family sites the VQC gains nothing.
- **How much of the gap is closed.** Between a site alone and pooled training, FedAvg closes 74% (sites) and 70% (whole-family
  sites) of the gap in naming for the MLP, and 86% and 58% for the VQC.

### 1.3 What federation costs against pooled training

Macro-F1 over the whole test block, mean ± sd over 15 runs:

| Model | Protocol | Pooled | FedAvg, IID | FedAvg, sites | FedAvg, whole-family sites |
|---|---|---|---|---|---|
| MLP | A | 0.40 ± 0.06 | 0.39 ± 0.05 | 0.36 ± 0.06 | 0.30 ± 0.05 |
| VQC | A | 0.38 ± 0.03 | 0.40 ± 0.02 | 0.37 ± 0.04 | 0.25 ± 0.06 |
| MLP | B | 0.24 ± 0.07 | 0.23 ± 0.09 | 0.23 ± 0.10 | 0.23 ± 0.12 |
| VQC | B | 0.25 ± 0.08 | 0.24 ± 0.08 | 0.24 ± 0.10 | 0.20 ± 0.12 |

- **On IID sites federation costs nothing measurable.** The means differ by at most 0.02 and the runs go both ways.
- **The more the sites differ, the more it costs under protocol A.** On whole-family sites FedAvg is lower than pooled training in
  14 of 15 runs for the MLP (mean −0.10) and in 15 of 15 for the VQC (−0.13). On the sites split the MLP loses 0.04 (lower in
  12 of 15 runs), and the VQC shows no clear loss (−0.01; lower in 7, higher in 6).
- **Under protocol B every model scores low,** the pooled ones included, and the differences are smaller than the spread between
  runs. The largest is the VQC's on whole-family sites (−0.05, lower in 10 of 15 runs).

### 1.4 Attack types that no site has seen

Under protocol B some types are missing from *every* site. For those types the MLP's gains from FedAvg are small: on
the sites split, family 0.41 against 0.36 alone and detection 0.63 against 0.59. On whole-family sites the VQC detects
them clearly less under FedAvg than alone (0.23 against 0.41). Federation passes on what *some* site has seen; it does
not create knowledge of attack types *no* site has seen.

### 1.5 The quantum model

The VQC is not better than the MLP of its size in any way that holds across the settings:
- Mean macro-F1 under FedAvg differs by less than 0.02 on IID sites and on the sites split. On whole-family sites,
  the VQC scores lower in 11 of 15 runs under protocol A (mean difference −0.05) and 10 of 15 under B (−0.03).
- Under protocol A, it names never-held types more often on the sites split (+0.03, higher in 11 of 15 runs) and less often on
  whole-family sites (−0.07, lower in 10 of 15).
- **It is unstable on whole-family sites.** The share of all attacks detected at 1% false alarms is 0.44 ± 0.32 under
  protocol A and 0.26 ± 0.36 under protocol B, against 0.97 ± 0.01 and 0.90 ± 0.24 for the MLP.

![Share of all attacks detected at 1% false alarms under FedAvg, one dot per run.](../../results/fed_final/summary/detected_attacks.png)

The figure shows what the means hide. Most runs detect nearly every attack, and some detect almost none.
- **Most low runs are the VQC's on whole-family sites:** 9 of 15 runs fall below 0.5 under protocol A and 12 of 15 under B. On
  the sites split it is 3 of 15 under A and 4 of 15 under B, and on IID sites 0 and 4 of 15.
- **Low runs are not limited to the VQC.** The MLP also falls below 0.5, in 1 of 15 runs on IID sites under each protocol and in
  1 of 15 on whole-family sites under B.
- **They are not limited to federation either.** The pooled VQC falls below 0.5 in 3 of 15 runs under protocol B.
- **The seed alone can decide.** On whole-family sites under protocol A, the VQC detects 0.06 to 0.92 of the attacks in the same
  fold, depending on the seed.

The learning rates were not tuned again for federated training, so part of the VQC's instability could come from that choice.
The earlier stand-in runs, at a fixed rate of 0.003, showed the same instability but a higher family score on whole-family
sites (0.49). Inputs and learning rate both changed since, so the cause of that drop is not separated here. The learning-rate
test of Phase 2 asks this question under rules fixed before its runs.

### 1.6 Checks

- **Exact copies don't explain the results.** On test rows with no twin in the training block, the macro-F1 of every FedAvg and
  pooled setting changes by less than 0.02, and the losses of 1.3 stay (whole-family sites, protocol A: −0.10 for the MLP and
  −0.11 for the VQC).
- **A stricter alarm (0.1% false alarms) gives no usable comparison.** The share of attacks detected then varies between runs by
  0.20 to 0.48 (sd), for both models and for pooled training too. So this chapter compares models at 1% only.
- **Reading the VQC with 1,024 shots** (the sampling noise of a real quantum computer, without its hardware errors) lowers its macro-F1 under FedAvg by 0.02 or less, and the
  share of attacks detected by 0.01 to 0.10, depending on the setting.
- **The optimizer restart makes no clear difference.** FedAvg starts a fresh optimizer every round. Pooled training with the same
  restarts scores within 0.03 of FedAvg on IID sites, for both models and both protocols.

### 1.7 Answer

Federation gives a small site the names of attacks that other sites have seen, with either model, and that is worth having. It adds
little to noticing them, costs accuracy when sites hold different attacks, and does not help with attacks that nobody has seen.
Replacing the classical model by a quantum model of the same size brings no consistent gain and makes detection less reliable when
sites hold whole families. These are results of a simulation on one dataset (section 8).

## 2. Threat model

`docs/THREAT_MODEL.md` (SEC-1) fixes who attacks, what each attacker sees and what it can change. This chapter
covers two of its four attackers:
- **Malicious client:** up to 20% of the clients, persistent and possibly colluding. It controls its own labels
  and its own update, and aims either to lower detection everywhere or to make one attack family invisible.
- **Curious server:** runs the protocol correctly but tries to learn about a site's data from that site's updates.

The other two attackers belong elsewhere. The outsider on the link is countered by the post-quantum channel
(Sheghaf's chapter, D15), and the outsider who only queries the released model is covered with membership
inference in section 6.

The threat model also says whose privacy matters. One flow record is a 10- or 100-packet window, and a device
produces thousands of near-identical windows: on the 35 features the models see, 73.9% of the cleaned rows have
at least one exact copy (D8, DATA-4). A guarantee per record therefore says little about a device or a site. Phase 1 privacy results are example-level and labelled so
(D13); device- and site-level guarantees need client-level differential privacy and come with the federated phase.

## 3. Poisoning attacks

Phase 1 tests **data poisoning**, in which a malicious client changes the labels of its own rows and otherwise
follows the protocol. It is the weakest attacker the threat model admits, needs no access to the training code,
and is hard to tell apart from an honest site with unusual data (Tolpegin et al., 2020). Attacks on the weights
themselves, such as scaling an update or planting a backdoor (Bagdasaryan et al., 2020; Fang et al., 2020), are out
of scope for Phase 1. The attack hook in `fqml/fl/batched.run_fedavg` already takes them (INTERFACES 3.2).

Two label attacks are defined in `docs/ATTACKS.md` (FED-2):
- **Label flipping:** every row of family c is relabelled c + 1 (mod 8). An untargeted attack that lowers quality
  everywhere.
- **Class suppression:** every row of one target family is relabelled Benign. This is the targeted attack an
  intruder wants: the detector learns that the intruder's own traffic is normal. Web attacks were chosen as the
  main target because they are rare (the model learns them from few rows) and dangerous; Mirai serves as a
  frequent, distinct control.

The malicious clients are chosen once, at random, before training (20% of the clients; on the sites split, only
among sites that hold the target family). They behave identically in every round. The server is not told which
clients are malicious, and the class weights are computed from the clean label counts, so the attacker cannot
shift them.

*[attack grid, DATA-6]* Class suppression of Web under FedAvg cuts the 3,000-parameter MLP's Web recall from 0.54 to
0.20 on IID sites and from 0.36 to 0.06 on the sites split, in 15 of 15 runs each. The 59-parameter MLP falls from 0.35
to 0.22 (12 of 15 runs) and from 0.19 to 0.01 (10 of 15). The mean macro-F1 of these four settings moves by about
0.02 at most, and the larger model's attack recall at 1% false alarms does not change (0.98). The attack is nearly
invisible in the headline numbers. This is why every result in this chapter is reported per family, never as macro-F1 alone.

A frequent family is safer, but not safe. Suppressing Mirai does almost nothing on IID sites (0.99 to 0.98 for the
larger model). On whole-family sites, where few sites hold it, the larger model's Mirai recall falls from 0.99 to 0.66:
it is lost in 5 of 15 runs and untouched in the other 10.

Label flipping is the visible attack: under FedAvg the larger model's macro-F1 falls from 0.49 to 0.38 on IID sites
(lower in 14 of 15 runs).

## 4. Robust aggregation and its cost on non-IID sites

FedAvg takes the row-weighted mean of the client updates, so a single client can move it arbitrarily far. The two
standard robust replacements (Yin et al., 2018) work coordinate by coordinate:
- **Coordinate-wise median:** each weight is the median of the clients' values for that weight.
- **Trimmed mean (β = 0.2):** the lowest and highest 20% of the clients' values are dropped for each weight, and
  the rest averaged.

Both ignore row counts and both are bounded by the spread of the honest values. They are implemented with the same
signature as FedAvg (`fqml/fl/robust.py`, FED-6), so the training loop does not change when the aggregator does.

These rules assume that honest clients agree and outliers are attackers. **On non-IID sites the assumption
fails**: an honest site that is the only one holding a family looks exactly like an outlier, and a robust rule may
discard what only that site knows. A defence is therefore judged by two numbers, never one:
1. what it **costs with no attacker** (the zero-attacker control);
2. what it **saves under attack**.

*[attack grid, DATA-6]* Under protocol A, with no attacker, median and trimmed mean cost nothing on IID sites (lower than FedAvg by more
than 0.02 macro-F1 in 1 and 2 of 30 runs). On whole-family sites, median scores below FedAvg in 24 of 30 runs (mean −0.14
macro-F1 for the 59-parameter MLP, −0.04 for the 3,000-parameter one) and trimmed mean in 15 of 30 (−0.04 and −0.01).
Under protocol B median is lower in 16 of 30 runs (8 of 15 for each model; mean −0.06 and −0.04).
The larger model shows why: with no attacker at all, both rules lose Mirai almost completely in 4 of 15 runs
and partly in a fifth, and its mean recall falls from 0.99 to 0.72 and 0.71. That is about as much as the Mirai attack itself costs under FedAvg. Under attack:
- On IID sites, both robust rules limit Web suppression (larger model: Web recall 0.46 with median and 0.42 with trimmed
  mean, against 0.20 with FedAvg, better in 15 of 15 runs each; smaller model: 0.30 and 0.28 against 0.22, better in 12
  of 15 each). They do not undo it: without the attack the same rules reach 0.54 and 0.53, and 0.33 and 0.33. They also
  limit label flipping (larger model: macro-F1 change −0.02 for both, against −0.10).
- On the sites split, where each site holds different attack types, **none of the three protects Web** (larger model:
  0.06 with FedAvg, 0.09 with median, 0.06 with trimmed mean; smaller model: 0.01, 0.03 and 0.02).
- On whole-family sites Web is not learned even without an attack, so its suppression cannot be judged there.

The defences that work when sites look alike fail in the setting federation is meant for. The attacker's site is
the only one that holds Web, and its poisoned update is indistinguishable from an honest site that never saw Web.
This is the hypothesis of `docs/THREAT_MODEL.md` §3, measured.

**Attack types no site trained on (protocol B).** *[attack grid, DATA-6]* Under protocol B, the Web type scored is one
that no site trained on (CommandInjection, SQL injection, XSS, a backdoor, or browser hijacking with file upload,
depending on the fold). Suppressing the Web types the sites *do* hold still hides it: under FedAvg the larger model's
recall on it falls from 0.61 to 0.30 on IID sites and from 0.58 to 0.16 on the sites split, in 15 of 15 runs each. The
poisoned model learns that Web-like traffic is benign, not only that certain rows are. On IID sites, median and trimmed
mean recover most of it (0.54 and 0.50; better than FedAvg in 15 of 15 runs each). On the sites split they recover
little and not reliably (0.27 and 0.26; better in 7 and 9 of 15 runs, worse in 3 and 2). Mirai types appear in the
protocol B test block in only 3 of the 5 folds (9 runs), which is too few to say how suppressing Mirai carries over.

**A note on reproducibility.** The same run with the same seed differs by up to 0.06 macro-F1 between the laptop and
the workstation for the 3,000-parameter MLP (0.002 for the 59-parameter one): small floating-point differences
between processors grow over 100 rounds of training. No single run is therefore used as evidence; every number in
this chapter is a mean over folds and seeds, with its spread.

*Still to add:* the VQC, protocol A, at its tuned learning rate (running since 24 Dec).

---

## 5. Tree models under federation

Gradient-boosted trees and random forests are the strongest classical detectors on tabular flow features, and E0
keeps centralised XGBoost as the ceiling every other model is measured against. A federated thesis therefore has to
say what happens to them when the rows cannot be pooled. Trees don't train by gradient steps on shared weights, so
FedAvg doesn't apply. There are three other routes:
1. **Histogram-based federated XGBoost.** Sites compute gradient histograms of their own rows, the server adds them,
   and every site grows the same trees (XGBoost's federated mode; NVIDIA FLARE's histogram recipe). It sends
   histograms, never rows, and grows the trees pooled training would grow, apart from the feature-quantile sketch.
2. **Federated bagging and cyclic boosting** (Flower's `FedXgbBagging` and `FedXgbCyclic`): either each sampled
   client adds trees to a shared model every round, or the clients boost in turn.
3. **A per-client ensemble.** Every site trains its own model once, on its own rows, and the server averages the
   sites' class probabilities, weighted by row count. One round, no row leaves a site, no new library.

**What could be used.** The first route needs an XGBoost build with the federated plugin. The project image pins
XGBoost 3.2.0 (`xgboost-cpu`, H-9), whose `xgboost.build_info()` reports `USE_FEDERATED: False`, and a ten-site run
(`experiments/fed5_xgb_federated.py`) stops at `assert is_distributed()`. Using it would take a requirements change,
with its own test against central XGBoost. Flower is in the image, but its two strategies weren't measured; bagging
run for a single round is close to the ensemble. The third route was measured (`experiments/fed5_trees.py`).

**The measurement.** *[D12]* XGBoost (200 trees, depth 6, learning rate 0.1) and Random Forest (100 trees) were
trained centralised and as per-client ensembles, with each site alone as the local-only baseline. Inputs are each
fold's DATA-6 top 8 (`IAT` and `Number` excluded), with 5,000 training rows per attack type and the same three splits
as sections 3–4. Scores are 8-class macro-F1 on the validation block, mean ± sd over 5 folds × 3 seeds.

| Protocol A | Central XGBoost | Central RF | XGBoost ensemble | RF ensemble | Site alone (RF), mean / worst |
|---|---|---|---|---|---|
| IID, 50 sites | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.586 ± 0.019 | 0.578 ± 0.019 | 0.555 / 0.538 |
| Sites, 10 × 8 attack types | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.520 ± 0.022 | 0.518 ± 0.026 | 0.327 / 0.244 |
| Whole-family sites, 10 × 3 families | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.431 ± 0.027 | 0.450 ± 0.025 | 0.222 / 0.138 |

- **The ensemble is worth having where federation is needed.** It beats the mean site training alone in every one of
  the 15 runs on every split: by 0.02 on IID sites, by 0.19 on the sites split and by 0.23 on whole-family sites.
- **It doesn't reach pooled training on non-IID sites.** Paired on fold and seed, the XGBoost ensemble is 0.03 below
  centralised XGBoost on IID sites (every run between −0.02 and −0.04). It is 0.10 below on the sites split and 0.18
  below on whole-family sites.
- **It loses whole families.** On whole-family sites the ensembles catch no DoS row in 7–8 of the 15 runs and no Web
  row in 4–5. The pooled models never lose a family under protocol A. A site that never saw a family gives it a low
  probability, and those sites outnumber the ones that did see it: the average outvotes the experts. This is the same
  failure as the robust rules of section 4, reached by a different route.
- **Protocol B** (validation types no site trained on): every model scores low, the pooled ones included (XGBoost
  0.396 ± 0.049), and the ensembles are within 0.05 of them. Spoofing goes uncaught in 12 of 15 runs and Mirai in 6,
  but the pooled models miss those families too, so the misses come from the unseen types, not from federation. DoS
  is the exception: on whole-family sites the ensembles miss it in 12 of 15 runs, the pooled models in 3–5.

The first measurement (24 Nov) used one fold and one seed, on stand-in inputs that still held `Number`. It gave the
same ordering, with smaller gaps to pooled training: 0.01 on IID sites and 0.14 on whole-family sites. The decision
rests on the ordering, which holds in every run, not on either set of decimals.

**Decision D12 (proposed).**
- E1 reports XGBoost and Random Forest federated as per-client ensembles.
- Centralised XGBoost is the ceiling, and the gap to it is reported per split.
- A one-round ensemble can't be updated round by round, so MLP-large and the 3,000-parameter MLP under FedAvg are the
  strong iteratively-trained federated baselines beside the VQC.
- Histogram-based federated XGBoost comes back only with a federated build and its own check against central XGBoost.

## 6. Privacy attacks

Federation keeps rows on their sites, but the updates and the final model are computed from those rows, and both can
reveal them. This section fixes the method before any run. The plan was pre-registered (`docs/PREREG_MIA.md`, PRIV-5),
so the settings and the decision rule can't be tuned to the result. The runs come after Gate 1.

**Who attacks.** Two attackers from the threat model (section 2):
- the **outsider with the final model**, who queries the released detector and reads its class scores;
- the **curious server**, who runs the protocol correctly but sees every site's model after local training. It is the
  stronger of the two, and the main one for a federated detector.

**The question.** Does a trained detector reveal which records it was trained on? And does the quantum model leak
less than a classical model of the same size, more, or the same? Three ways of training are compared: exact
(state-vector) training, finite-shot training (1,024 shots) and DP-SGD at ε ∈ {8, 4, 1}. They are placed **on one
axis**, an empirical ε from a canary audit, and compared **at equal validation accuracy**. A model must not be called
more private only because it learned less.

**The attacks.**
1. **Loss threshold** (Yeom et al., 2018): a record is called a member when the model's loss on it is low. It needs no
   reference models, and every other attack must beat it.
2. **Offline likelihood-ratio attack** (LiRA; Carlini et al., 2022), with 8 reference models trained on non-member
   data. The target's loss on a record is compared with the reference models' losses for that record. It is strongest
   at low false-positive rates, which is where a leak matters.
3. **Curious server:** both attacks on each site's model after local training, against that site's members.

The setting favours the attacker: 10 sites of 500 rows and 20 local epochs per round, with the realistic federated
setting beside it. If no leak shows where it is easiest to find, none is expected in practice.

**Twins.** On the 35 features the models see, 73.9% of the cleaned CICIoT2023 rows have at least one exact copy
(61.1% on all 37 columns, `IAT` included; D8, DATA-4). Any attack would call a non-member that copies a member a
member, and so would a model that leaks nothing. So members and non-members are drawn from different twin groups,
keyed on the 35 input features: the same keys as E0's no-twin scores, not the cleaner's `dup_group`, which also
counts `IAT`.

**The canary audit.** 1,000 canaries are each put into the training data with probability 1/2. After one training run
the attacker guesses "in" for the 100 highest-scoring canaries and "out" for the 100 lowest. The number of correct
guesses gives a lower bound on ε at 95% confidence (Steinke, Nasr and Jagielski, 2023). One run per arm keeps the
quantum arms affordable.
- **Primary canaries:** random points with random labels, which only memorisation can fit. They are the most exposed
  records, so they give the audit the most power.
- **Secondary canaries:** real rows with a random wrong label. They measure what an IDS-realistic record leaks.
- For the DP arms, the empirical ε must stay below the accountant's ε. For the exact and finite-shot arms, it is the
  only privacy number there is.

**The checks already run.** *[PRIV-3, #68]* The DP-SGD module and the audit were checked on real rows before any
PRIV-5 run.
- Against Opacus, on the same MLP, the noise multipliers and ε agree at both targets (ε = 8: σ 0.538 in both; ε = 1:
  σ 1.143 in both).
- One pre-specified criterion failed: validation macro-F1 at ε = 8 differed by 0.052, against a limit of 0.05. Over
  25 seeds the gap averages +0.003 (95% CI −0.014 to +0.020), with a per-seed spread of 0.040. So a one-seed
  difference of that size is chance, but the pre-specified verdict stays "fail".
- The canary audit stays below the accountant at every ε. Its lower bounds are 2.00 at ε = ∞, 0.34 at ε = 8 and 0.00
  at ε = 1 (184, 129 and 105 of 200 guesses correct).

**What counts as a result** (fixed in PREREG_MIA §7):
- **A leak:** the best attack's AUC interval excludes 0.5 in at least 2 of 3 seeds.
- **One arm leaks less than another** only if, at validation macro-F1 within 0.01, its empirical ε is lower in every
  seed.
- **Finite shots count as a privacy mechanism** only if the finite-shot VQC sits below the exact one on the
  ε-against-accuracy curve. At 1,024 shots, shot noise adds about 15% to the DP noise's standard deviation for `vqc`
  (Q-1b, re-measured on real rows; *[PRIV-3, #68]*), so the expected answer is no measurable privacy from shots alone.
  It is tested, not assumed. Shot noise is never subtracted from a DP budget, because no accountant covers it.
- **The claim is example-level only** (D13). The privacy unit is one row (one 10- or 100-packet window). The data has
  no device column, so nothing here is a guarantee for a device or a site; that needs client-level DP.

## 7. The secure channel (with Sheghaf)

*Draft by Sheghaf, 24 Dec 2026, for Kareem's review. Its measured cost (E7) belongs to Sheghaf's chapter and is only
referenced here.*

The defences of sections 4 and 6 act inside the federation: robust aggregation on a site that misbehaves, DP-SGD on
what the weights reveal. Neither helps against the outsider on the link between a site and the server (section 2).
That attacker can read, change, drop or replay messages, and can record them today to decrypt them later. The last
case is the reason for post-quantum cryptography here: a large quantum computer would break the X25519 key exchange
that protects most links today, and a recording does not expire. Model updates carry information about a site's
traffic (section 6), so they may need to stay private for years.

**What the channel does** (D15, `docs/PQ_CHANNEL.md`).
- **Session keys** come from ML-KEM-768 (FIPS 203) combined with X25519, new for every connection. An attacker has to
  break both to read a recording.
- **Identities:** the server and every site sign the handshake with an ML-DSA-65 key (FIPS 204). The other side has that
  key pinned in advance, so there is no certificate authority to attack.
- **Messages** are encrypted and authenticated with AES-256-GCM and numbered, one key per direction.
- **Models** are also signed by themselves, with their round, purpose and sender, so a stored model can be checked later.

**What was tried against it.** *[E7, synthetic rows]* A man in the middle that knows the protocol ran fourteen attacks
on TCP connections between a site and the server, on one machine (`results/e7/attacks.md`): reading the weights,
changing each field of the handshake, posing as the server or as a site, an unknown site, pushing one side to weaker
settings, changing the global model, changing a site's update, replaying an old round, dropping and renumbering updates,
sending the server its own models back as updates, replaying a whole session, forging a stored model, and opening eight
connections that say nothing.
- Without protection, twelve of the fourteen succeed. Of the other two, a downgrade does not apply, because nothing is
  weaker, and eight silent connections hold up nobody.
- With the channel, the first thirteen fail. The recorded bytes show neither the global models nor the site's updates,
  and each of the other twelve ends in a named error that closes the connection or refuses the model. Eight silent
  connections again have no effect.
- The classical setting (X25519, Ed25519) stops the same thirteen. This is expected: no attacker in the lab has a quantum
  computer. The difference between the two settings is what a recording is worth later. That rests on the standards and
  cannot be shown by an experiment.

**What it does not cover.** The channel proves *who* sent an update, not that the update is honest. A site with a valid
key that suppresses an attack family passes every check above, and section 4 shows that on sites with different attack
types the robust rules do not stop it either. The signature does say which site to investigate. Message sizes and
timing stay visible, and an attacker who cuts the line stops the training. So can one who opens many connections: the
server handles 32 unfinished handshakes at once, so 32 or more silent connections can still keep honest sites out.

## 8. Limits

These are the limits of what this chapter's results can support. Each is stated so that no number is read as covering
more than it does.
- **Simulated federation.** Every federated run is a simulation on one machine. The sites are partitions of one
  dataset: IID, sites holding 8 attack types each, or sites holding whole families. They are trained with a batched
  FedAvg loop whose result equals sequential training (largest difference 2e-10). No result covers network failures,
  stragglers, sites joining or leaving, or real organisations with different hardware and traffic.
- **One measurement campaign.** All results are on CICIoT2023, one lab's capture. The sites are slices of the same
  campaign, so they share devices, tools and recording settings; real sites would differ far more. The two-lab run
  with CICIoMT2024 (FED-8) is a dry run on one split. Its cleaner is ready (DATA-8b); it still needs its site
  manifest and the check that shared features mean the same in both datasets (DATA-9). It uses CIC's own train/test
  split as published, so its scores are also reported without exact twins.
- **Shortcuts in the features.** `Number` turned out to be the packet-window size the data was recorded with, not a
  property of the traffic. With it, protocol B caught 98% of unseen attacks at 1% false alarms; without it, 52%. It is
  excluded everywhere (D9). Two features still carry part of the window size and are kept as a named limitation (D9
  outcome, 3 Dec). Without `Tot sum`, unseen-type detection under protocol B with the top 8 falls from 0.974 to 0.787,
  and without `Tot sum` and `Rate`, to 0.492, while protocol A falls by 0.07–0.10 macro-F1 in every case. So the
  protocol B numbers in this chapter may be optimistic for a detector that sees only one window size.
- **Exact copies.** On the model's 35 input features, 73.9% of rows have an exact copy (61.1% on all 37 columns;
  D8, DATA-4), so a test row often has a twin in training. Twins are always judged on the input features.
  Scores are also reported on test rows with no twin in training, and membership inference draws members and
  non-members from different twin groups.
- **Attack results for two MLPs only, so far.** Sections 3–4 use DATA-6 inputs and the test block, like section 1, but
  the VQC's runs are not finished. The Dirichlet α = 0.5 split named in `docs/ATTACKS.md` was not run on DATA-6;
  whole-family sites were run instead.
- **Learning rates tuned without federation.** Sections 1, 3 and 4 use the learning rates E0 chose for centralised training.
  A rate tuned for federated training on non-IID sites could change the results, the VQC's most of all.
- **No conclusion from one run.** On 30 Nov, a single run suggested that FedAvg's per-round optimizer reset, not
  federation, cost 0.08 macro-F1 on IID sites. Over 15 runs there is no such gap, on stand-in inputs or on DATA-6:
  centralised, centralised with the reset, and FedAvg are within 0.03 for both models and both protocols.
  - On the stand-in grid, the same arm moved by up to 0.27 between seeds of one fold.
  - The same seed differs by up to 0.06 between two machines.

  Every number here is a mean over folds and seeds with its spread, and no finding rests on a single run.
- **Attacks limited to labels.** Malicious sites change only their own labels (label flipping, class suppression),
  and at most 20% of sites are malicious. Out of scope (`docs/THREAT_MODEL.md` §2):
  - model-replacement and scaling attacks on the weights;
  - backdoor triggers;
  - Sybil attacks beyond 20% of sites;
  - a server that deviates from the protocol;
  - gradient inversion;
  - attack traffic crafted to evade the trained detector.
- **Robust aggregation tested in two forms.** Coordinate-wise median and trimmed mean are tested. Rules that weigh
  clients by trust or history, such as Krum or FLTrust, are not.
- **Privacy is example-level only** (D13), and the privacy results come after Gate 1 (section 6).
- **No quantum advantage is claimed.** The VQC is compared with classical models of the same size and with random
  Fourier features. Under federation it names never-held attack types about as often as the same-size MLP on the
  sites split and less often on whole-family sites, where it is also unstable and detects far less (section 1). The quantum circuits
  are simulated exactly, with finite shots only as a test of shot noise; no result covers hardware noise.

---

## References
- E. C. P. Neto, S. Dadkhah, R. Ferreira, A. Zohourian, R. Lu, A. A. Ghorbani. CICIoT2023: a real-time dataset and
  benchmark for large-scale attacks in IoT environment. *Sensors* 23(13), 2023.
- B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas. Communication-efficient learning of deep networks
  from decentralized data. *AISTATS* 2017.
- T.-M. H. Hsu, H. Qi, M. Brown. Measuring the effects of non-identical data distribution for federated visual
  classification. arXiv:1909.06335, 2019.
- D. Yin, Y. Chen, K. Ramchandran, P. Bartlett. Byzantine-robust distributed learning: towards optimal statistical
  rates. *ICML* 2018.
- V. Tolpegin, S. Truex, M. E. Gursoy, L. Liu. Data poisoning attacks against federated learning systems.
  *ESORICS* 2020.
- E. Bagdasaryan, A. Veit, Y. Hua, D. Estrin, V. Shmatikov. How to backdoor federated learning. *AISTATS* 2020.
- M. Fang, X. Cao, J. Jia, N. Gong. Local model poisoning attacks to Byzantine-robust federated learning.
  *USENIX Security* 2020.
- T. Chen, C. Guestrin. XGBoost: a scalable tree boosting system. *KDD* 2016.
- L. Breiman. Random forests. *Machine Learning* 45(1), 2001.
- D. J. Beutel, T. Topal, A. Mathur, X. Qiu, J. Fernandez-Marques, Y. Gao, L. Sani, K. H. Li, T. Parcollet,
  P. P. B. de Gusmão, N. D. Lane. Flower: a friendly federated learning research framework. arXiv:2007.14390, 2020.
- M. Abadi, A. Chu, I. Goodfellow, H. B. McMahan, I. Mironov, K. Talwar, L. Zhang. Deep learning with differential
  privacy. *CCS* 2016.
- S. Yeom, I. Giacomelli, M. Fredrikson, S. Jha. Privacy risk in machine learning: analyzing the connection to
  overfitting. *IEEE CSF* 2018.
- N. Carlini, S. Chien, M. Nasr, S. Song, A. Terzis, F. Tramèr. Membership inference attacks from first principles.
  *IEEE S&P* 2022.
- T. Steinke, M. Nasr, M. Jagielski. Privacy auditing with one (1) training run. *NeurIPS* 2023.
