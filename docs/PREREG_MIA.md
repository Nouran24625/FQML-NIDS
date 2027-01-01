# FQML-NIDS — Membership-inference plan, pre-registered (PRIV-5)

**Owner:** Kareem (attacks and defences) · **Reviewer:** Nouran · **Status:** proposed, Phase 1 (23 Nov 2026);
amended before any run: 25 Nov (§5 canaries, §3 model names), 3 Dec (§5), 4 Dec (§3 twin share), 10 Dec
(§3, §5 twin key), 24 Dec (§2–§7, Nouran's review in #115), 25 Dec 2026 (§3, §4, §6, §7, Nouran's review of
#116) and 1 Jan 2027 (§3–§7, the choices the Stage 1 code needs); see "Amendments"
**Runs:** after Gate 1 (the pilot is not part of Phase 1). Written before any membership-inference run, so the
settings, metrics and decision rule below cannot be tuned to the result.
**Depends on:** DP-SGD module and checks (PRIV-2, PRIV-3, Nouran), δ and the privacy unit (D13, Nouran), shot
setting (Q-1, Q-1b, E5), threat model (`docs/THREAT_MODEL.md` §2, §4).

## 1. Question
Does a trained detector reveal which traffic records it was trained on, and does the quantum model leak less,
more or the same as a classical model of the same size? Exact (state-vector) training, finite-shot training and
DP-SGD are placed on **one axis**, an empirical ε from a canary audit, and compared **at equal validation
accuracy**, so that a model is not called "more private" only because it learned less.

## 2. Attackers (from the threat model)
- **Outsider with the final model:** black-box; queries the released global model and reads its class scores.
- **Curious server:** sees what a client sends it. Audited on the client's **next update**: one more round of local
  training from the final global model (`experiments/priv5_fed_audit.py`). White-box on the client update; this is the
  stronger attacker and the main one for a federated detector.

## 3. Setting chosen to favour the attacker
If no leak shows here, none is expected in the realistic setting; if one shows, its size in the realistic setting
is measured next.
- Protocol A, fold 0, 3 seeds (0, 1, 2). Top-8 features from DATA-6, IAT never used (D9).
- **Small clients, many local epochs:** 10 clients of 500 rows, 20 local epochs per round, 20 rounds; plus the
  realistic reference (the FED-4 setting: 50 clients, 50 local steps).
- **Row sets, all from the training block of fold 0** (never the validation or test blocks: they come from other periods
  of the capture, so an attack could tell the periods apart instead of membership), disjoint, with no twin group (below)
  in two sets. The three sets are drawn together, attack type by attack type, with a fixed seed per run (the run's
  seed), before the members are dealt to the 10 clients:
  1. **members**, 5,000 rows: the rows of the 10 clients;
  2. **non-members**, 10,000 rows in no client's data, two per member of the same attack type;
  3. **reference rows**, 10,000 rows, two per member of the same attack type, used only to train §4's reference models.
  If an attack type has too few twin groups for this 1 : 2 : 2 split, all three sets shrink for that type in the same
  ratio and the other types fill the totals in proportion; the clients then get the members that result. The counts per
  type are reported. In the realistic reference (50 clients) the non-members and reference rows keep these sizes, and
  their shares per attack type follow its members.
- **Twins handled:** two rows are twins when the model **cannot tell them apart**, i.e. they are equal on the 35
  input features (no `IAT`, no `Number`; D9). On those features 73.9% of cleaned rows have at least one exact copy
  (DATA-4 §2, `no_iat`; dropping `Number` merges no further rows, D9), against 61.1% on all 37 columns. A
  non-member that is an exact copy of a member would be scored as a member by any attack and also by a perfect
  "no leak" model, which biases the AUC. Members and non-members are therefore drawn from **different twin
  groups, keyed on the 35 input features**: the same 64-bit row keys as E0's twin test (`fqml.exp.e0.row_keys`,
  DATA-4's `feature_set_keys`). The cleaner's `dup_group` is **not** used for this: it is keyed on all 37
  columns, `IAT` included, so two rows the model sees as identical can sit in different `dup_group`s. The audit
  reports how many candidate rows this removes.
- **Models:** `vqc` and `mlp_p64` (MatchedMLP, same parameter count); `vqc_noent` as the entanglement control.
  All built with `fqml.models.classical.build` (CLS-1), the factory E0 uses.
- **Arms per model:**

  | Arm | Trained | Attackers | Why there |
  |---|---|---|---|
  | exact, small clients and realistic reference | federated (`run_fedavg`) | outsider, curious server | the setting the question is about |
  | exact | centrally (`dp_fit`, ε = ∞), on the same 5,000 members | outsider | the baseline of the next two arms |
  | finite shots, 1,024 (E5; `vqc` and `vqc_noent` only) | centrally | outsider | the batched FedAvg loop has no finite-shot mode |
  | DP-SGD at ε ∈ {8, 4, 1}, δ and privacy unit from D13 | centrally (`dp_fit`) | outsider | the guarantee is per row; federated DP needs client-level DP, which is not built |

  Central arms are compared with central arms and federated with federated, never across.

## 4. Attacks
1. **Loss threshold** (Yeom et al., 2018): a record is called a member when the model's loss on it is low.
   Cheap, no reference models; the baseline every other attack must beat.
2. **Offline likelihood-ratio attack** (LiRA, Carlini et al., 2022) with 8 reference models, each trained like the
   target on a random 5,000 of the 10,000 reference rows (§3), so none has seen an evaluated member, non-member or a
   twin of one. The target's logit-scaled confidence on a record is compared with the reference models' mean for that
   record, with **one variance shared by all records** (the global-variance version Carlini et al. use when there are
   few reference models). Stronger at low false-positive rates, which is where a leak matters.
3. **Curious server:** the same two attacks applied to the next update (§2) of **client 0**, the client that also holds
   the canaries in §5's audit, on that client's members (about 500 with small clients). They are scored against
   non-members matched to them: from the 10,000, two per member of the same attack type (about 1,000), drawn with the
   run's seed. If a type has too few, the ratio is lowered equally for all types; the count is reported. The reference
   models get the same extra round of local training, on reference rows.

## 5. Canary audit: empirical ε
- m = 1,000 canaries, each included in training independently with probability 1/2, k = m / 10 guesses on each
  side, 95% confidence: the settings of `fqml.privacy.audit.run_audit` (PRIV-3), so the DP check and this audit
  are one procedure and one code path.
- **Primary canaries (decide the result):** the audit module's canaries, points drawn uniformly in [0, π]^8 with a
  uniformly random label. Only memorising a point can fit it, so they are the most exposed records and give the
  audit its greatest power; they are the canaries of Steinke, Nasr and Jagielski (2023).
- **Secondary canaries (reported, do not decide):** rows of the training distribution with a **random wrong
  label**, drawn from rows whose 35-feature twin group (§3) has no other row in the training sample (so no twin
  carries the true label into training). They measure what an IDS-realistic record leaks. They are drawn with
  `fqml.privacy.audit.make_canaries(..., rows=, labels=, return_index=True)`: m distinct given rows, each with a
  uniformly random wrong label, included with probability 1/2 (added 3 Dec, D13 review). The caller passes only
  the eligible rows (35-feature twin groups with no other row in the training sample, §3) and leaves the drawn rows
  out of the ordinary training data.
- **Federated arms:** `run_audit` trains centrally (`dp_fit`). For the federated arms the canaries are placed on
  one client and the model is trained with `fqml.fl.batched.run_fedavg`; the guessing and the bound
  (`guess_and_count`, `epsilon_lower_bound`) are reused unchanged. That wrapper is `experiments/priv5_fed_audit.py`
  (Kareem, #48).
- **The canary client's size:** 500 ordinary rows plus the included canaries, about 500, so about half of its 1,000 or so
  rows are canaries. This is kept on purpose: it favours the attacker, like the rest of §3. The exact count is
  reported (`client_rows`).
- **The audit's ceiling:** with 200 guesses and 95% confidence the bound cannot exceed **4.19**, reached when all 200 are
  right. An arm at the ceiling is reported as "at least 4.19", and two arms at the ceiling as "no difference shown". For
  scale, PRIV-3's run at ε = ∞ gave 2.00.
- **One-run audit** (Steinke, Nasr and Jagielski, 2023): the attacker scores every canary, guesses "in" for the
  top k and "out" for the bottom k; the number of correct guesses gives a lower bound on ε at 95% confidence. One
  training run per arm, so the quantum arms stay affordable.
- For the DP arms the empirical ε must stay **below the accountant's ε** (a check of the DP module, as in PRIV-3);
  at ε = 8 this check cannot fail, because the ceiling is 4.19, so only ε = 4 and ε = 1 test anything;
  for the exact and finite-shot arms it is the only privacy number there is.

## 6. Metrics
- **AUC** of each attack on members against non-members, with a 95% bootstrap interval over records.
- **True-positive rate at 1% and 0.1% false-positive rate** (Carlini et al., 2022: average-case AUC hides leaks of
  a few records). For the outsider, 10,000 non-members put 10 false positives behind the 0.1% rate. For the curious
  server only the 1% rate is reported: with about 1,000 non-members it rests on 10 false positives, and the 0.1% rate
  would rest on one.
- **Empirical ε** from the canary audit (§5), with its confidence level.
- **Validation accuracy** (8-class macro-F1 and attack recall at 1% FPR) of every arm, so that arms are compared at
  equal accuracy: privacy is read off the curve of empirical ε against macro-F1, not from single points.

## 7. Decision rule (fixed now)
- **A leak** = the AUC of **LiRA** is above 0.5, one-sided: the 5th percentile of its bootstrap distribution over
  records is above 0.5, in at least 2 of 3 seeds. Decided separately for each arm and attacker. The loss attack is
  reported beside it and does not decide.
- **"Leaks less"** between two arms = at matched validation macro-F1, the empirical ε of one arm is lower in every seed.
  Otherwise the result is reported as "no difference shown". Matching, in this order:
  1. the two arms' macro-F1, each averaged over the 3 seeds, differ by at most 0.01 (one seed's gap is noisier than that:
     SD 0.040 at ε = 8, D13);
  2. if not, and both models have the central DP arms: each model's ε is read at the same macro-F1 from its own curve
     (per seed; its points are joined by straight lines in the order of the accountant's ε: 1, 4, 8, exact), at the
     middle of the macro-F1 range that the curves of all three seeds and both models cover. If any of these curves
     crosses that macro-F1 more than once, the pair is "not matched";
  3. otherwise (no such range; federated arms can match only by step 1): "not matched", and no comparison is made.
- **Finite shots as a privacy mechanism** is supported only if the finite-shot VQC sits below the exact VQC on the
  ε-against-accuracy curve. Q-1 already shows shot noise at 1,024 shots is under 10% of DP noise at σ = 1, C = 1,
  so the expected result is no measurable privacy from shots alone; it is tested, not assumed.
- Every arm is reported, including the ones with no leak.

## 8. Not tested here
Attribute inference; gradient inversion (reconstructing records from updates); inferring **which attack types a
site has seen** from its updates (`docs/THREAT_MODEL.md` §4, a follow-up); site-level membership (whether a whole
organisation took part), which needs client-level DP and is stated as such in D13.

## Amendments
- **25 Nov 2026, before any run (§5, §3).** The first version described only in-distribution wrong-label canaries;
  the PRIV-3 audit code (`fqml/privacy/audit.py`, merged 24 Nov) uses uniform random points. Both are kept, with the
  audit module's canaries as the primary ones, so one audit serves PRIV-3's DP check and this plan. Model names now
  follow the E0 factory (`mlp_p64`). No membership-inference run existed when this was changed.
- **3 Dec 2026 (§5).** The secondary canaries' code exists now (`make_canaries` with `rows=`,
  D13 review); §5 names it instead of "asked of Nouran". The canaries themselves are unchanged. No
  membership-inference result is in the repository.
- **4 Dec 2026 (§3), before any run.** Wording of the twin share: "56.5% of cleaned rows have an exact copy" was
  the share of surplus copies (1 − distinct / rows). The share of rows with at least one exact copy is 61.1%
  (DATA-4, `results/data/ciciot2023_quality_v1.md` §2; D8). Only the number and its wording change; members and
  non-members are still drawn from different `dup_group`s. No membership-inference run exists.
- **10 Dec 2026 (§3, §5), before any run.** The twin rule is keyed on the 35 input features instead of `dup_group`.
  `dup_group` is built by the cleaner over all 37 columns, `IAT` included, but the models never see `IAT` or
  `Number`; dropping `IAT` makes many more rows identical (rows with a copy 61.1% → 73.9%, DATA-4 §2), so a member's
  input-identical twin could otherwise be drawn as a non-member, the bias §3 exists to prevent. Found while
  reviewing IAT-DOC (#80). The keys are E0's (`fqml.exp.e0.row_keys`), so E0's no-twin scores and this plan use
  one definition of a twin. No membership-inference run exists, and no setting, metric or decision rule changes.
- **24 Dec 2026 (§2–§7), before any run.** Nouran's review (#115), before this plan is accepted. No membership-inference
  run exists. Added or fixed: where non-members come from, and a third, disjoint set of rows for the reference models;
  the global-variance version of LiRA; which arms are federated and which central; the canary client's size; the
  audit's ceiling of 4.19; the curious server's update as the code computes it; the numbers of members and
  non-members. **The decision rule changes in two places:** LiRA alone decides whether an arm leaks, with a one-sided
  test (it was the best attack, picked after seeing the results, with a two-sided interval), and macro-F1 is matched
  on the mean over seeds or on the curve (it was per seed). The 128-shot arm is dropped: E5 trains with 1,024 shots only.
- **25 Dec 2026 (§3, §4, §6, §7), before any run.** Nouran's review of #116. No membership-inference run exists. The
  reason for leaving out the validation and test blocks is corrected: in fold 0 they are earlier blocks, not later ones.
  Now stated: the three sets are drawn together before the members are dealt to clients; the curious server attacks
  client 0's update and is scored against non-members matched to that client's members; its true-positive rate at 0.1%
  is not reported; the order in which a curve's points are joined, and that a curve crossing the chosen macro-F1 more
  than once means "not matched". Federated arms can still match by step 1 only.
- **1 Jan 2027 (§3–§7), before any run: what the Stage 1 code needs that the plan left open.** Stage 1 is the canary
  audit (§5) and the loss attack (§4.1), an optional extra after the Gate 1 sign-off (Phase 2 plan, changes note); LiRA
  (§4.2), and with it the leak verdict of §7, stays in Phase 3. Code: `fqml/privacy/mia.py`,
  `experiments/mia_stage1.py`, `experiments/mia_stage1_summary.py`. No membership-inference run exists, and no
  setting, metric or decision rule above changes. Fixed now:
  1. **Members per attack type (§3):** an equal share of the 5,000 (E0's per-type cap, D11 part 1), about 147 over
     the 34 types. A type with too few twin groups for its share gets what it has; the others take the rest in equal
     shares.
  2. **How the sets are drawn (§3):** one row per 35-feature twin group; within a type the groups are drawn in
     proportion to their rows, then shuffled, and only then cut 1 : 2 : 2 into members, non-members and reference rows.
     Cutting in draw order would give the members the large duplicate groups and move the AUC away from 0.5 with no
     leak. Twin groups whose rows carry more than one attack type (conflict groups, D8) are left out of every set, so
     "the same attack type" is defined; their count is reported.
  3. **Small clients (§3):** members dealt IID; all 10 clients train every round; 20 local epochs of 500 rows at batch
     64 = 157 local steps. **Realistic reference:** `experiments/fed_final.py`'s setting: 50 IID clients, 20 per round,
     100 rounds, 50 local steps of 64. Both with E0's fold-0 learning rate (the file PRIV-4 used) and a fresh Adam
     every round.
  4. **Central arms (§3):** PRIV-4's training (D13: `dp_fit`, Poisson q = 256 / n, C = 1, δ = 1e-6, σ for 100
     epochs, patience 10 on E0's early-stopping sample) on the members plus the included canaries.
  5. **Secondary canaries (§5):** a training run of their own for every arm and seed (same members, same seed), so the
     primary run keeps the canary client of §5 (about 1,000 rows, half of them canaries). Drawn one row per twin group,
     from groups with no row in any of the three sets and of one attack type only.
  6. **Finite shots (§3, §7):** the 1,024-shot arm trains with shots (parameter shift, E5), chooses its epoch on exact
     validation scores (E5) and is attacked on exact outputs, like every other arm, so it measures what shot noise in
     training does.
  7. **Metrics (§6):** the AUC's 95% interval is the percentile interval of 1,000 bootstrap resamples, members and
     non-members resampled separately; TPR at an FPR α uses the threshold that lets at most ⌊α · n⌋ non-members
     through; validation accuracy is read on the full validation block of fold 0 (the test block is never read).
  8. **Which arms §7 compares:** `vqc` vs `mlp_p64` and `vqc` vs `vqc_noent`; central arm by arm (exact, ε = 8, 4, 1;
     step 1, then the curves), federated per setting and attacker (step 1 only); the 1,024-shot arm of `vqc` and
     `vqc_noent` against the same model's exact arm (step 1), otherwise against its curve at the shot arm's
     macro-F1, seed by seed ("supported" only if lower in every seed).

## References
- S. Yeom, I. Giacomelli, M. Fredrikson, S. Jha. Privacy risk in machine learning: analyzing the connection to
  overfitting. IEEE CSF 2018.
- N. Carlini, S. Chien, M. Nasr, S. Song, A. Terzis, F. Tramèr. Membership inference attacks from first
  principles. IEEE S&P 2022.
- T. Steinke, M. Nasr, M. Jagielski. Privacy auditing with one (1) training run. NeurIPS 2023.
