# Attack data: a leakage-aware benchmark from CICIoT2023 and CICIoMT2024 — draft (Ganna)

**Status:** first draft of chapter 3, 31 Dec 2026, written from `docs/thesis/OUTLINE_data.md` and the files on `main`
(cbdf885).
- **Numbers** carry their source: *[DATA-1b]*, *[DATA-4]*, *[Checkpoint 1]*, *[D16]*, *[DATA-8b]*, *[FED-8]*,
  *[E0 tables, 29 Dec]*. The E0 numbers come from the final tables; Gate 1 was not signed when this was written.
- **Open parts** are marked **[TO FILL]**: the feature check (DATA-9), the shared-records count (#104) and the
  label-error comparison. No value is guessed.
- **References** marked † still need a check of the full entry before submission.

---

## 1. Why the data needs its own chapter

A detector can score well for two reasons: it has learned what attacks look like, or it has learned how the dataset
was made. A test score alone does not tell the two apart. On CICIoT2023, published accuracies are at or near 0.99,
but the dataset paper's own F1 for 8 and 34 classes is about 0.72 and 0.71 (Neto et al., 2023), and an independent
study that removed duplicates and `IAT` and held out blocks of capture time reached a macro-F1 of 0.733 (Aziz et al.,
2026). Chapter 2 reviews these results.

This chapter describes what the models in this thesis see and which scores can be trusted. It makes four points:

1. Many rows of CICIoT2023 are identical, and some identical rows carry different labels. This sets a ceiling on
   the 8-class score that no model can pass (section 4).
2. Some features describe the recording and not the traffic. One of them, `Number`, explained most of an apparent
   98% detection of unseen attacks (section 5).
3. The way the data is split decides what a score means. We use three protocols, each for a different claim
   (section 6).
4. A second dataset from the same laboratory is a much harder test. We examine why with three data checks
   (sections 8 and 9).

## 2. How CICIoT2023 was recorded

CICIoT2023 was recorded at the Canadian Institute for Cybersecurity (Neto et al., 2023). It has 33 attacks and benign
traffic. We group them into eight families: Benign, DDoS, DoS, Recon, Web, BruteForce, Spoofing and Mirai. Three
properties of the recording matter for everything that follows.

**One experiment per attack.** Each attack was run as one experiment, and all traffic captured during it carries that
attack's label. Benign traffic is one 16-hour capture. The numbered files of one attack are therefore pieces of one
run, not independent recordings.

**A row is a window, not a flow.** The features of a row are averages over consecutive packets: 100 packets for DDoS,
DoS and Mirai, and 10 packets for benign traffic and the other families. The authors chose the window per attack.

**Labels come from file names.** We use the per-capture release: 309 CSV files with 34 labels. Fifteen attack types
have a single file, so a split by file cannot be built for them. For the other types it would still leak, because
their files are pieces of the same run. The merged release cannot be used: it has no file name and no row order, and
both are needed to build the folds.

## 3. Cleaning without throwing evidence away

An early version of our cleaned file capped and shuffled the rows and deleted exact duplicates. It was retired,
because after these steps it is no longer possible to split by time or to measure how much duplication there was.
The version used in this thesis marks problems instead of deleting them (decision D8):

- Rows with missing or infinite values are removed: 1,040 of 46,776,700. This leaves 46,775,660 rows.
- The file name and the position of each row in its file are kept.
- Exact duplicates and rows with conflicting labels are marked, not removed.
- No attack type is thinned. Sub-sampling is done later, on the training side of each fold only.

The raw and cleaned files have fingerprints (SHA-256) in the repository, so a row number means the same row on every
machine. The cleaned file was built twice, on two machines, and both copies match *[DATA-4]*.

**Table 3.1.** Rows per family *[DATA-4]*.

| Family | Attack types | Rows | Share |
|---|---:|---:|---:|
| Benign | 1 | 1,098,126 | 2.35% |
| DDoS | 12 | 33,983,922 | 72.65% |
| DoS | 4 | 7,844,894 | 16.77% |
| Recon | 5 | 690,521 | 1.48% |
| Web | 6 | 24,828 | 0.05% |
| BruteForce | 1 | 13,064 | 0.03% |
| Spoofing | 2 | 486,435 | 1.04% |
| Mirai | 3 | 2,633,870 | 5.63% |
| **Total** | **34** | **46,775,660** | **100%** |

DDoS and DoS make up 89% of the rows. A model that is good only at floods therefore has a high accuracy, which is
why this thesis reports macro-F1 and detection per attack type.

## 4. Duplicates, conflicts and the ceiling

**Duplicates.** With all 37 features, 61.1% of rows have at least one exact copy. The models do not see `IAT` and
`Number` (section 5). Without `IAT` the share is 73.9%; removing `Number` as well changes nothing *[DATA-4]*.

**Conflicts.** Some identical rows have different labels. On the model inputs, 39.2% of all rows are in a group of
identical rows that spans more than one family. The affected rows are mostly DoS (61.1% of its rows) and DDoS (39.6%);
for no other family is it above 7.5%. The cause is visible in the types: a TCP, UDP or SYN flood looks the same in
these features whether it was recorded as DoS or as DDoS. The binary task is barely affected: only 0.15% of rows are
in a group that contains both benign and attack rows.

**The ceiling.** Identical rows must get the same prediction, so the best possible model gives each group its most
common label. On the protocol A test folds this reference rule reaches a macro-F1 of 0.955 for 8 classes, and an F1 of
only 0.713 for DoS. If DDoS and DoS are merged into one family (the 7-class task), it reaches 0.997. This is the
reason why every result is reported for both tasks (decision D17). The models are far below the ceiling: the best
reference model in E0, XGBoost on all features, has an 8-class macro-F1 of 0.633 *[E0 tables, 29 Dec]*. Identical rows
therefore explain only a small part of the error.

**Twins.** A *twin* is a test row whose feature values also occur in the training rows of its fold. A model can get
it right from memory.

**Table 3.2.** Share of test rows with a twin in training, on the model inputs *[DATA-4]*.

| Fold | Protocol A | Protocol B |
|---:|---:|---:|
| 0 | 67.5% | 0.3% |
| 1 | 70.0% | 55.9% |
| 2 | 68.6% | 58.8% |
| 3 | 73.2% | 0.4% |
| 4 | 69.3% | 64.9% |

Protocol B tests attack types that are not in training, so its twins need an explanation. They are mostly the same
flood of the other family: in fold 2, for example, DDoS-TCP_Flood is held out while DoS-TCP_Flood stays in training.

Because of these shares, E0 reports every score a second time on the test rows without a twin. The difference is
small: under protocol A the 8-class macro-F1 of the quantum model `vqc` moves from 0.426 to 0.422, that of the
classical model of the same size from 0.434 to 0.428, and that of XGBoost from 0.633 to 0.627 *[E0 tables, 29 Dec]*.
The twins are many, but they do not carry the results.

## 5. Shortcut features

A shortcut is a feature that helps on this dataset for a reason that would not exist in a real network.

**`Number` is the window size.** It is 100 in 99.1–99.9% of the rows of every attack type recorded with 100-packet
windows, and 10 in 99.9–100% of the rows of the other families *[DATA-4]*. This holds even for DDoS-SlowLoris, a slow
attack with little traffic. The value therefore follows the recording setting and not the traffic. A deployed sensor
uses one window size for everything, so the feature would carry no information there.

The effect on the results is large. With `Number`, an XGBoost model detected 98.0% of rows from unseen attack types
at 1% false alarms. Without it, the same model detected 51.9%, while its 8-class macro-F1 on seen types moved only
from 0.607 to 0.587 *[Checkpoint 1, fold 0]*. Most of the apparent ability to detect new attacks was the recording
setting. `Number` is not an input of any model in this thesis.

**`IAT`: a published finding that did not replicate.** Public audits report that `IAT` takes only a few values and
separates DDoS from DoS almost perfectly (Mohammed-Baqir†), and that models depend on it strongly (Aziz et al.,
2026; Kim, 2026†). In the per-capture files we find a median of 30,732 distinct values per file, and a separation of
at most 0.565 (0 = none, 1 = perfect) between families that share a window size, DDoS and DoS included *[DATA-1b]*.
The audits may have used another release of the same capture; we could not confirm this. We remove `IAT` anyway: it
changes the 8-class macro-F1 by at most 0.003 in every split we tried (decision D9). A later study reports that in
CICIoMT2024 `IAT` behaves as a capture clock (Noura and Salman, 2026a), which is one more reason not to use it.

**`Tot sum` and `Rate`: kept, and named as a limitation.** Both are related to the window size, but they also separate
families that share one, so they carry information about the traffic. A rule for this case was written before the
check was read: a feature is dropped if it separates the two window sizes nearly as well as `Number` (0.90 or more)
*and* its removal lowers the detection of unseen types sharply while the score on seen types barely changes. Neither
feature meets either part (separation 0.778 and 0.810). The models do depend on them, however. Without both, the
detection of unseen types at 1% false alarms falls from 0.701 to 0.416 for `vqc` and from 0.981 to 0.892 for the
classical model of the same size *[E0 tables, 29 Dec, protocol B sensitivity check]*.

**`Time_To_Live` and `Variance`.** In 52–80% of the flood rows `Time_To_Live` is exactly 64, the default starting
value of Linux systems. It points to the attacking machines in the laboratory, so it stays out. `Variance` behaves
exactly like the square of `Std`, so the feature selection never picks both.

## 6. Splits that measure what we claim

**Protocol A: seen attacks, later in time.** Each attack type is cut, in recorded order, into five blocks. Fold *k*
tests on block *k*, validates on the next block and trains on the other three. At every boundary between blocks of
different roles, 100 rows are dropped (fewer for the four smallest types). Every row is a test row once.

Two measurements support this choice *[Checkpoint 1, fold 0, validation]*. First, the gap is large enough: with gaps
of 0, 100 and 1,000 rows the 8-class macro-F1 is 0.571, 0.575 and 0.576, so rows next to a boundary do not inflate
the score. Second, the split matters: a random split of rows gives 0.628 where protocol A gives 0.575. Most of the
difference is a change over time that a random split hides. Under protocol A, 32% of the DoS-UDP_Flood validation
rows are predicted as Mirai; under the random split almost none are (258 rows).

**Protocol B: unseen attack types.** Inside every family with two or more types, the types are divided into five
groups. Fold *k* tests on one group and validates on the next, and neither is seen in training. Benign traffic and
the single BruteForce type are split in time, as in protocol A.

**Protocol C: another dataset.** The protocol A models are scored on CICIoMT2024 without any training or tuning on it
(section 8).

**What the files cannot confirm.** Protocol A assumes that rows inside a file, and the numbered files of an attack,
are in recorded order. The per-capture files have no timestamp, and `IAT` cannot replace one *[DATA-1b]*. The gap test
is consistent with the assumption but does not prove it.

## 7. Model inputs

Of the 37 features in the cleaned file, 35 remain after `IAT` and `Number` are removed. Every setting below is fitted
on a sample of the fold's training rows (at most 20,000 per attack type) and then applied unchanged to the validation
and test rows (DATA-6):

1. Features with a heavy tail are log-transformed, by a fixed rule.
2. Each feature is clipped to its 1st and 99th percentile and scaled to [0, π], the input range of the quantum
   circuit. All models, quantum and classical, get the same inputs.
3. The features are ranked by mutual information with the family. The best eight are kept, one per qubit, and a
   feature is skipped if its rank correlation with an already chosen one is 0.95 or more.

**The choice is stable.** Across the five protocol A folds, `Tot sum`, `AVG`, `Header_Length`, `ack_count`, `Rate` and
`TCP` are chosen every time. `Max` is chosen in four folds, `Min` and `ack_flag_number` in two, and `Protocol Type`
and `HTTPS` in one (`results/preprocess/`). Note that `Tot sum` and `Rate`, the two features of the limitation in
section 5, are among the six.

## 8. A second dataset: CICIoMT2024 and protocol C

CICIoMT2024 comes from the same laboratory, in a separate campaign: 18 attacks against 40 medical IoT devices, 25 real
and 15 simulated (Dadkhah et al., 2024). We use the Wi-Fi and MQTT part: 72 files with 8,775,013 rows.

**What the two datasets share** (decision D16). All 37 features exist in both under the same names. Five families are
shared (Benign, DDoS, DoS, Recon, Spoofing), and 13 types match by name, benign included. Two cases needed a decision:

- `TCP_IP-DoS-ICMP` has no counterpart in CICIoT2023. It is scored as a DoS type that the models have never seen.
- The five MQTT attack types have no matching family. They count as attacks in the attack-or-benign scores and are
  left out of the family scores.

**Table 3.3.** CICIoMT2024 rows as scored in protocol C *[D16]*.

| Family | Rows |
|---|---:|
| Benign | 230,339 |
| DDoS | 5,846,623 |
| DoS | 2,222,205 |
| Recon | 131,402 |
| Spoofing | 17,791 |
| MQTT types (attack or benign only) | 326,653 |
| **Total** | **8,775,013** |

**Duplicates.** With all 37 features, 40.9% of the rows have an exact copy, and there are no cross-family conflicts
*[DATA-8b]*. In the federated site split built from CICIoMT2024 (35 model inputs), 13.3% of the rows in the dataset's
own test files are identical to a training row of that split; the share is 31.2% for DDoS-ICMP and zero for benign
traffic *[FED-8]*. This does not affect protocol C, whose models are trained on CICIoT2023 (section 9.2 counts the rows
the two datasets share).

**The result that needs an explanation.** The alarm threshold of each model is set for 1% false alarms on CICIoT2023
validation traffic. On the benign traffic of CICIoMT2024 the same thresholds give between 9% and 53% false alarms,
depending on the model (Table 3.4). The dataset changed, and the threshold no longer means the same thing.

**Table 3.4.** Protocol C at the threshold for 1% false alarms on CICIoT2023, mean over five folds *[E0 tables, 29
Dec]*.

| Model | Parameters | Attack recall | False alarms on CICIoMT2024 |
|---|---:|---:|---:|
| `vqc` | 64 | 0.305 | 13.0% |
| `mlp_p64` | 59 | 0.520 | 9.3% |
| `vqc_lin` | 120 | 0.384 | 10.8% |
| `vqc_noent` | 120 | 0.834 | 39.8% |
| `mlp_p120` | 127 | 0.724 | 29.4% |
| `rff` | 4,104 | 0.691 | 52.7% |

The three models with the highest recall also raise the most false alarms, and the spread between folds is large (each
fold's models are scored on the same CICIoMT2024 rows, so this is spread between models, not sampling error). The family
scores fall as well: the 8-class macro-F1 goes from 0.426–0.495 under protocol A to 0.041–0.137 under protocol C for
these models. Under protocol C it averages only the five shared families that have rows, so it is not the same average
as under A, and the two cannot be compared directly. The fall appears for quantum and classical models alike, which
points to the change of data rather than to the model type.

## 9. Three data checks

The checks ask whether the two datasets are comparable, and whether their labels can be trusted.

### 9.1 Feature check: do the features carry over? (DATA-9)

The same column name does not prove the same computation. For every one of the 35 features, the check compares the
values of the 13 matched types in the two datasets in two ways: the distance between the two distributions
(Kolmogorov–Smirnov statistic and shift of the median), and the score of a small decision tree that sees only this
feature, trained on CICIoT2023 and tested on both datasets. A feature that works on the first dataset and fails on
the second does not carry over. The pass limits are written down before the check is run.

**[TO FILL]** The pass limits, the table with pass or fail for each feature, and how many of the eight model inputs
pass.

### 9.2 Shared records (#104)

If a CICIoMT2024 row is identical to a CICIoT2023 training row, the second dataset is not fully independent for that
row. The script counts these rows on the 35 inputs, per fold and attack type.

**[TO FILL]** The counts, and protocol C read again in their light. For now, every protocol C score is computed on all
rows, because the shared rows are not marked yet.

### 9.3 Label errors

Both datasets take the label from the name of the capture file, so every row recorded during an attack is labelled as
that attack, including the ordinary traffic of other devices. Noura and Salman (2026a) rebuilt both datasets from the
packet captures and derived labels from the sender of each packet. In 14 of the 33 CICIoT2023 attack captures and 2
of the 18 CICIoMT2024 captures, most packets belong to records that their rules assign to the ordinary traffic of
other devices. For the XSS capture the share is about 98%. They also note that the difference between DoS and DDoS
follows the file name and not the number of attacking machines, which agrees with the conflicts of section 4.

Their labels come from rules and were not verified independently; an audit of 782 sampled records by language-model
reviewers bounds their error. Their records are one-second flow records that they rebuilt from the packets, not the rows
of CICIoT2023, so the number of our rows in each capture cannot be read from their counts. The authors state that the
published tables cannot be repaired, because a row does not record which packets it was made from.

They also report that correcting the labels lowers the benign false-alarm rate on CICIoMT2024 from 8.11% to 0.36%, for a
model on the published features. Their features and splits differ from ours. For Table 3.4 this is a possible reason to
check, not a cause that we have shown.

What our cleaning does about this:

- It **marks** identical rows with different labels, and scores are also reported without them. This covers the
  DoS–DDoS conflicts and the few attack rows identical to a benign row.
- It **does not detect** a wrong label on a row that has no identical partner. Ordinary traffic inside an attack
  capture keeps the attack label. We expect this to matter most for families with few rows, such as Web.

**[TO FILL]** The list of affected captures from the full paper, how many of our rows each holds, and which E0 results
rest on them.

## 10. Limits

- **One laboratory.** Both datasets come from the same institute. Protocol C tests another campaign, not another
  network.
- **One run per attack.** The five folds are pieces of the same run of each attack, and benign traffic is a single
  capture. The folds are not independent recordings.
- **Row order is assumed**, not proven (section 6).
- **Two window-related features are kept** (`Tot sum`, `Rate`), and the detection of unseen types depends on them.
- **Labels are file names.** Ordinary traffic inside an attack capture is counted as attack (section 9.3).
- **Small families.** Web and BruteForce have 24,828 and 13,064 rows. Their scores rest on little data.
- **Protocol C was fixed late.** The rule that decided whether it is reported was changed after its scoring had begun
  (`docs/PREREG_E0.md` §7, 19 Dec). It is reported beside protocol A and decides nothing.
- **Other datasets.** CICIDS2017 (corrected release), Edge-IIoTset and UNSW-NB15 were downloaded and fingerprinted but
  are not used.

---

## References
- E. C. P. Neto, S. Dadkhah, R. Ferreira, A. Zohourian, R. Lu, A. A. Ghorbani. CICIoT2023: a real-time dataset and
  benchmark for large-scale attacks in IoT environment. *Sensors* 23(13), 5941, 2023.
  https://www.mdpi.com/1424-8220/23/13/5941
- S. Dadkhah, E. C. P. Neto, R. Ferreira, R. C. Molokwu, S. Sadeghi, A. A. Ghorbani. CICIoMT2024: attack vectors in
  healthcare devices — a multi-protocol dataset for assessing IoMT device security. *Internet of Things* 28, 2024.
  https://unb.ca/cic/datasets/iomt-dataset-2024.html (DOI still to be added)
- H. N. Noura, O. Salman. IoT-PRISM: CICIoT2023, CICIoMT2024 and CIC IIoT 2025 rebuilt from their packet captures, with
  sender-derived labels, leakage-controlled splits and flow features for intrusion detection. arXiv:2612.10484, 2026
  (preprint; 2026a, as in chapter 2). https://arxiv.org/abs/2612.10484
- B. Aziz, E. H. Makiyah, U. Oragwu. Leakage-controlled attack classification with cyber kill chain stage mapping for
  IoT devices in SOHO environments. *Electronics* 15(22), 5421, 2026. https://www.mdpi.com/2079-9292/15/22/5421
- † Mohammed-Baqir. Deep network intrusion detection through data engineering. GitHub repository with manuscript.
  https://github.com/Mohammed-Baqir/Deep-Network-Intrusion-Detection-through-Data-Engineering
- † Kim. Leakage-aware IIoT IDS. Manuscript, 2026. https://github.com/homyungkim/leakage-aware-iiot-ids
