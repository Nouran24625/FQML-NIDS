# DATA-9 spec: feature check between CICIoT2023 and CICIoMT2024, and its pass limits

**Status:** PROPOSED (31 Dec 2026). The limits count only once all four members have approved the PR that adds this file.
**Owner:** Ganna · **Reviewers:** Nouran, Kareem, Sheghaf
**Depends on:** D16 (matched types), DATA-8b (#101) · **Needed by:** thesis Chapter 3, FED-8 (two-lab run)
**Code:** `scripts/data/feature_stability.py` · **Pre-registration:** `docs/PREREG_E0.md` §7, row of 31 Dec 2026

The script has run on toy data only. It runs on the real data once, after this PR is merged, and the result is
reported whatever it is.

## In short

The check asks, for each of the 35 input features: *does it mean the same thing in CICIoT2023 and CICIoMT2024?*
A feature **passes** if it meets all four limits.

| # | Question | Measure | Limit |
|---|---|---|---|
| 1 | Are its values similar for the same attack? | KS distance, median over the 13 matched types (benign and 12 attack types) | at most **0.30** |
| 2 | Are its values similar for benign traffic? | KS distance on benign rows | at most **0.30** |
| 3 | Is benign traffic still in the normal range? | Share of CICIoMT2024 benign rows outside the 1st–99th percentile of CICIoT2023 benign rows | at most **5%** |
| 4 | Does what it teaches still work? | Drop in mean recall of a small one-feature model, from CICIoT2023 to CICIoMT2024 | at most **0.10** |

Every feature gets one of four results:

- **Pass:** all four limits are met.
- **Fail:** at least one limit is missed. The table says which one.
- **Not informative:** the one-feature model is close to guessing already inside CICIoT2023 (mean recall below 0.25, where
  guessing among five families gives 0.20). Limit 4 then says nothing, so the feature is listed apart. It must still
  meet limits 1 to 3; otherwise it is a fail.
- **Undecided:** a matched type has no rows in one of the datasets.

## Why these limits

The numbers are judgement calls. We know no accepted standard for them. Each has a reason that can be defended:

**Limits 1 and 2: KS at most 0.30.** KS is the largest gap between two distributions: 0 means the same and 1 means no
overlap. It has a direct meaning. If someone had to guess from this feature alone which dataset a row comes from, the
best single cut-off would be right in (1 + KS) / 2 of the cases. At 0.30 this is 65%, where guessing gives 50%.
The limit is far above sampling noise: the smallest matched type, Recon-Ping_Sweep, has 926 rows in CICIoMT2024, and
there KS values up to about 0.06 appear by chance.

*Why benign has its own limit:* the problem we want to explain is false alarms, and those come only from benign rows.
In a median over 13 types, a benign shift could disappear.

**Limit 3: at most 5% outside the normal range.** In E0 the alarm threshold is set so that 1% (and 0.1%) of the fold's
benign validation rows score above it and raise an alarm. So the edge of the distribution matters more than its middle,
and KS says little about the edge. For a continuous feature, 2% of the CICIoT2023 benign rows are outside the range by
construction, and the limit allows 2.5 times that. For a feature with many equal values the share is lower, and it is 0%
for a constant one, so the 2% is only a reference.

**Limit 4: a drop of at most 0.10.** This is a proposal like the others. The shortcut rule of 3 Dec (decision D9) also uses
0.10, but for the detection of unseen attacks, not for mean recall, so it does not justify this number.

## Reported beside the limits

- **The worst attack type:** the largest KS distance among the 12 attack types, with the name of the type, because a
  median can hide it. Benign is not part of it, because limit 2 covers benign alone. The median of limit 1 stays over
  all 13 types.
- **The score on CICIoT2023** of each feature's small model. A feature that is useless there cannot drop, so it would
  pass limit 4. If the score is below 0.25, the feature is "not informative" and not "pass".
- **The normal difference.** The same measures are taken between two parts of CICIoT2023: the first against the last time
  block, and for the small model the test against the validation block of each fold. This shows how much difference is
  normal inside one dataset. It decides nothing.

## What we already knew when writing this

This has to be stated in the report, because the limits are not blind to everything:

- **Known:** the protocol C scores, with 9.3–52.7% false alarms at the CICIoT2023 threshold for 1% false alarms (E0
  report, Table 1b); that preliminary two-lab runs (FED-8) exist; the rows per type and the duplicates in CICIoMT2024;
  the single-feature results inside CICIoT2023 (DATA-4).
- **Known since 31 Dec, after the limits were written:** the count of identical rows between the two datasets (#104). It
  compares whole rows and does not show how any single feature differs. The limits did not change after it.
- **Not known:** any comparison of a single feature between the two datasets. The script has run only on toy data.

To show that the conclusion does not depend on 0.30, the report also gives the number of passing features at 0.20 and
0.40. Only 0.30 decides.

## What the result changes, and what it does not

- **Phase 1 stays as it is.** No model is retrained and no protocol C score changes.
- **Chapter 3, section 9.1:** the table with pass or fail, and how many of the eight inputs of each fold pass.
- **The two-lab run (FED-8, Kareem).** The rule, fixed before the check runs: the run is reported as comparable only if
  all eight inputs of protocol A fold 0 pass: `Tot sum`, `AVG`, `Header_Length`, `ack_count`, `Rate`, `TCP`, `Min` and
  `Protocol Type`. "Not informative" counts as passed here, because such a feature meets limits 1 to 3. "Fail" and
  "undecided" do not. If one does not pass, it is not swapped for another feature, and the run is reported as "not
  comparable". Preliminary two-lab runs already existed when this rule was written.
- **A fail does not prove the cause.** It shows that a feature differs, not that it caused the false alarms. Wrong labels
  (section 9.3) are another possible reason.

## How it is measured

1. **Only the 13 matched types of D16, with the same number of rows per type from both datasets, for every measure**, so
   a different mix of attacks cannot look like a feature that changed. The count is that of the dataset with fewer rows
   of the type, at most 20,000, evenly spread in time. The normal difference uses at most the same count.
2. **Mean recall over the five shared families**, not macro-F1, which changes with the class sizes.
3. **The folds of protocol A** for the part inside CICIoT2023, averaged over the five folds.
4. **A tree with at most 8 leaves** on one feature. On toy data, a depth limit of 3 missed one of the five families even
   when the feature separated them perfectly.
5. **The cleaned values, not the DATA-6 inputs that the models saw** (log for some features, then a clip to the 1st–99th
   training percentiles of the fold). KS does not change under the log and cannot rise after the clip, so on KS the
   check is stricter than what the models see.
6. **A lock:** the script refuses to run without `--limits-approved <PR number>`.

After the merge, from the repository root in the project image:

    python scripts/data/feature_stability.py --limits-approved <PR number>

It writes `results/data/feature_stability.json` and `.md`. If a median moved but the feature has no spread in
CICIoT2023 (IQR 0), the shift is written as `null` with the reason. Both are internal until the Gate 1 sign-off.
