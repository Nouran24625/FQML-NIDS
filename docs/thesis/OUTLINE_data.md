# Thesis chapter outline — Attack data: a leakage-aware benchmark from CICIoT2023 and CICIoMT2024 (WRITE)

**Author:** Ganna · **Status:** outline, Phase 1 (12 Dec 2026) · Each section names the repository file or task its
content comes from, and whether that result exists yet. The chapter answers the data question behind E0: what do
the models actually see, and which scores can be trusted? (The implementation plan puts this material in chapter 5
with Sheghaf's federated-learning part; how the two are joined is to be agreed with Sheghaf.)

## 1. Why the data needs its own chapter
- Published CICIoT2023 accuracies near 0.99 come from random row splits; the dataset paper's own 8- and 34-class
  F1 is about 0.71; with duplicates, `IAT` and capture time handled, the published reference falls to macro-F1
  about 0.73, and across datasets from about 0.93 to 0.33 (Q-5, `docs/notes/Q-5_published_results.md`, in #88).
- Quantum IDS papers inherit the same problems (QML-IDS: split not described, each value the best of five
  backends; PRIV-6, `docs/notes/PRIV-6_survey_errata.md`).

## 2. How CICIoT2023 was recorded
- The lab, the 33 attacks in 7 categories plus benign, our 8 families; each attack run as one experiment, benign
  as one 16-hour capture (Neto et al. 2023; `docs/DATASETS.md`).
- Rows are window averages over 10 or 100 packets, not flows (section 5).
- The per-capture CSVs: 309 files, 34 labels; 15 attack types have one file, so a split by file is impossible for
  them and leaky for the rest (DATA-1, `docs/DATASETS.md`).

## 3. Cleaning without throwing evidence away
- Cleaner v1: every row kept (46,775,660), row order and file kept, exact duplicates and conflicting labels
  marked, not deleted; why the Phase 0 file (v0) was retired (D8, Phase 0 amendments,
  `fqml/data/clean_ciciot2023_v1.py`).
- Fingerprints of the raw and cleaned files, so every `row_id` is the same on every machine
  (`data/checksums.json`).
- Class balance: DDoS 72.65% of rows, BruteForce 0.03% (13,064 rows) (DATA-4 §1).

## 4. Data quality: duplicates, conflicts, twins and the ceiling
- 61.1% of rows have an exact copy (37 features); 73.9% on the model inputs; 39.2% of rows sit in cross-family
  conflicts, 61.1% of DoS (DATA-4 §2, `results/data/ciciot2023_quality_v1.md`).
- The ceiling: no model on these features can pass 0.955 8-class macro-F1 (DoS ceiling F1 0.71), but 0.997 with
  DDoS and DoS merged, which is why the 7-class task is reported (D17, DATA-4 §3).
- Twins: about 70% of protocol A test rows have an exact copy in training; under protocol B many "unseen" flood
  rows are copies of the other family's flood. Twin key on the 35 inputs, so no-twin scores are reported for every
  E0 result (DATA-4 §4, PREREG_E0 §2, PREREG_MIA amendment #92).

## 5. Shortcut features
- `Number` is the packet-window size: it caused Checkpoint 1's 98.7% unseen-type detection (0.98 → 0.52 without
  it); dropped (D9 addition).
- `IAT`: the published "few values per capture" finding does not replicate on the per-capture CSVs; dropped
  anyway at no measured cost (D9, DATA-1b).
- `Tot sum` and `Rate`: window-correlated but carry traffic information; kept under the 3 Dec rule and named as a
  limitation; protocol B sensitivity check (PREREG_E0 §7, `--exclude noTotRate`, #82).
- `Time_To_Live` marks the attacker hosts (64 = Linux default) and stays out; `Variance` = `Std`² (DATA-4 §5–6).
- Source text: IAT-DOC (`docs/notes/iat_and_number.md`, #80; rule wording in #97).

## 6. Splits that measure what we claim
- Protocol A: time-blocked folds with a gap of 100 rows; the gap test (0.571 / 0.575 / 0.576 at 0 / 100 / 1,000);
  random rows inflate by about 5 points; the DoS-UDP_Flood → Mirai drift that only a time split shows (D8a,
  Checkpoint 1, `data/folds/ciciot2023_A.json`).
- Protocol B: unseen attack types inside a family (`data/folds/ciciot2023_B.json`).
- What the CSVs cannot confirm: rows and file numbers in recorded order (DATA-1b) — stated as a limitation.

## 7. Model inputs
- 35 features after D9; per-fold preprocessing fitted on training rows only, scaled to [0, π]; top 8 by mutual
  information, one of `Std`/`Variance` (DATA-6, `fqml/data/preprocess.py`, INTERFACES 2.5.0).

## 8. A second campaign: CICIoMT2024 and protocol C
- Same lab, 40 medical IoT devices; the same 37 features by name, five shared families, 13 attack types matched;
  `TCP_IP-DoS-ICMP` as an unseen DoS type; MQTT types scored only as attacks; every row scored (D16, DATA-8a,
  `results/data/ciciomt2024_d16.md`).
- Same names do not prove the same computation: the feature stability audit (DATA-9).
- Cleaner, quality report, cross-dataset twins and the protocol C and FED-8 manifests (DATA-8b spec v2, #100;
  it replaced #87).
- **Status:** spec v2 in #100; the protocol C code is in #101. DATA-9 (feature stability audit) has not been run,
  and the twin report (spec §6) is still to do. The cut-off for protocol C moved from 11 Dec to 16 Dec 12:00 and
  has passed; the team now wants to start C this semester, and Nouran will set the new date (pending).

## 9. Other datasets
- CICIDS2017 cleaner, labels and time-ordered split (DATA-7, D10): after Gate 1.
- Edge-IIoTset and UNSW-NB15: fingerprinted, not used in Phase 1.

## 10. Limits
- One lab and one capture per attack; row order assumed, not proven; window-correlated features kept; benign is a
  single capture; class imbalance leaves Web and BruteForce with few rows; protocol C depends on the same feature
  extractor meaning the same thing in both campaigns.
