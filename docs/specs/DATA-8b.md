# DATA-8b spec: CICIoMT2024 cleaner, label map, quality report, protocol C and FED-8 manifests

**Status:** final; Q1–Q7 decided (Q1–Q3, Q5 by Nouran, 6 Dec; Q4 and Q5 confirmed by Kareem in his review of #87; Nouran's four review points of #87 applied, 14 Dec). Approved by Ganna (#100, 18 Dec); the interface change still needs Kareem and Sheghaf (section 5). Built in #101: deliverables 1–4, 6 and 8 (protocol C part); 5 (Ganna, cross-dataset twins) in #104; 7 (Kareem, FED-8 manifest) built 24 Dec, INTERFACES 2.8.0 · **Owner:** Ganna · **Reviewers:** Nouran (protocol C), Kareem (FED-8)
**Interface change:** INTERFACES 2.5.1 → 2.6.0 (after #82; sections 1.1, 1.2 and 5; `evaluate()` skips y < 0 in the
multiclass scores). Needs approval from all four; section 5 is Sheghaf's.
**Date:** 4 Dec 2026 · **Depends on:** DATA-8a and D16 (#70, merged) · **Needed by:** DATA-9, protocol C runs, FED-8

> Drafted off the workstation. The code checks were done against `main` 58644e5 on 6 Dec. Nouran answered Q1,
> Q2, Q3 and Q5 on 6 Dec. Kareem confirmed Q4 (`S`) and Q5 in his review of #87. Nouran's review of #87 (protocol C
> thresholds and inputs, the five shared families with MQTT as an extra, the §7.1 wording, the read-only hard
> link) is applied in sections 6, 7.1 and 12.

---

## 1. What DATA-8b delivers

| # | Deliverable | Path |
|---|---|---|
| 1 | Cleaner for CICIoMT2024 with the same columns as cleaner v1, plus `is_attack` and `cic_split` | `fqml/data/clean_ciciomt2024_v1.py` |
| 2 | Cleaned file and its fingerprint | `data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet`; `interim/ciciomt2024_v1` in `data/checksums.json` |
| 3 | Cleaning report (counts per step, per file, per attack type; row ranges) | `results/data_reports/ciciomt2024_clean_v1.json` |
| 4 | Label map for CICIoMT2024 (D16), with the `c7m` variant | `fqml/data/label_maps/ciciomt2024.yaml`, same format as `ciciot2023.yaml` (`families`, `variants.c7m`, `map`); test in `tests/test_protocol_c.py` |
| 5 | Quality report in the DATA-4 format, plus the cross-dataset and cross-split duplicate counts | `results/data/ciciomt2024_quality_v1.json` + one-page `.md` |
| 6 | Protocol C manifest | `data/folds/ciciomt2024_C.json` |
| 7 | FED-8 site manifest (one fold) | `data/folds/ciciomt2024_S.json` (Q4) |
| 8 | Tests | `tests/test_protocol_c.py` (cleaner, label map, protocol C manifest rule, `evaluate()` with y < 0, runner scoring path) and `tests/test_run_id.py` (protocol C run IDs); the FED-8 manifest test comes with deliverable 7 and the twin-count tests with deliverable 5 |

## 2. Input

- `data/raw/ciciomt2024/WiFI_and_MQTT/attacks/CSV/{train,test}/*.pcap.csv`: 72 files, 8,775,013 rows,
  one 45-column header, fingerprint `raw/ciciomt2024` (DATA-8a).
- No label column: the attack type comes from the file name (as in CICIoT2023).

### File name → attack type, part, CIC split
Names look like `TCP_IP-DDoS-ICMP3_train.pcap.csv`, `ARP_Spoofing_test.pcap.csv`.

- `cic_split` = `train` or `test` (the suffix).
- `part` = the trailing number before the suffix (ICMP1 … ICMP8); none = 0.
- `native_label` = the name without the suffix and without the part number (`TCP_IP-DDoS-ICMP`).
- Any name that does not parse, or a type missing from the label map: the cleaner stops.

**Note:** cleaner v1's `file_seq()` reads the digits right before `.pcap.csv`. For CICIoMT2024 names the
`_train` / `_test` suffix sits there, so `file_seq()` would return 0 for every file and the order would
fall back to the file name. DATA-8b needs its own parser (above).

## 3. Row order (`row_id`)

Inside the cleaned file: attack types in label-map order; inside each type, **CIC test files first, then
the CIC train parts in part order**; rows as they are in each file. Nothing is shuffled.

Why test first: it lets the FED-8 manifest put its gaps only on the train side (section 7.2), so
validation and test blocks are never trimmed.

**Time-order assumption (stated, not measured).** Row order inside a file and the part numbering
(ICMP1 … ICMP8) follow capture time, the same assumption protocol A makes for CICIoT2023. CICIoMT2024 has
no timestamp column among its 45 (checked in `results/data/ciciomt2024_d16.json`, 6 Dec), so it cannot be
checked.
How CIC built its train/test split is unknown.

## 4. Columns of the cleaned file

Same as cleaner v1 (INTERFACES 1.1), in the same order, plus two new columns:

| Column | Type | CICIoMT2024 content |
|---|---|---|
| `row_id`, `file`, `file_seq`, `row_index` | as v1 | `file_seq` = the part number from section 2 |
| `native_label` | str | CICIoMT2024 type, e.g. `TCP_IP-DDoS-ICMP` |
| `family` | str | D16 map; `MQTT` for the 5 MQTT types |
| `y` | int64 | 0–7 family index for the 5 shared families; MQTT rows: see Q1 |
| **`is_attack`** | int8 | **new** · 0 for Benign, 1 for every attack row, MQTT included. The binary scores use this column |
| **`cic_split`** | str/category | **new** · `train` or `test`: the CIC folder the row came from |
| `dup_group` | int64 | as v1: hash of the float32 values of the 37 features, within CICIoMT2024 |
| `conflict` | int8 | as v1 (0 / 1 / 2) |
| `sample_rate` | float32 | 1.0 for every row (no cap: protocol C uses all rows) |
| features | float32 | the 37 cleaner-v1 features, same names and order. The 8 extra columns are dropped |

- Rows with NaN or ±inf are removed and counted per file, as in v1. Nothing else is removed.
- Duplicates are marked, not deleted (D8). Conflicts are marked, `--conflicts keep`.

## 5. Label map (D16)

| Family (y) | CICIoMT2024 types |
|---|---|
| Benign (0) | Benign |
| DDoS (1) | TCP_IP-DDoS-ICMP, -SYN, -TCP, -UDP |
| DoS (2) | TCP_IP-DoS-SYN, -TCP, -UDP, **-ICMP** (no CICIoT2023 counterpart type; D16) |
| Recon (3) | Recon-OS_Scan, Recon-Ping_Sweep, Recon-Port_Scan, Recon-VulScan |
| Spoofing (6) | ARP_Spoofing |
| MQTT (see Q1) | MQTT-DDoS-Connect_Flood, MQTT-DDoS-Publish_Flood, MQTT-DoS-Connect_Flood, MQTT-DoS-Publish_Flood, MQTT-Malformed_Data |

- Indices follow the CICIoT2023 family order (Benign, DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai),
  so a model trained on CICIoT2023 reads CICIoMT2024 labels directly. Web (4), BruteForce (5) and
  Mirai (7) have no rows.
- `c7m` variant: DDoS and DoS merged, as for CICIoT2023.

### Q1: how MQTT rows are encoded. **Decided (Nouran, 6 Dec): y = −1, `is_attack` = 1**
The runner and metrics assume classes 0–7, so y = 8 is ruled out. Proposal: **y = −1** for MQTT rows,
`is_attack = 1`. Checked against `main` 58644e5 (6 Dec):
1. **Binary scores work as they are:** `fqml.eval.metrics.binary` counts `y != 0` as attack, so MQTT rows
   (y = −1) count as attacks.
2. **Multiclass scores do not:** `multiclass()` raises `ValueError` for any class index outside 0..k−1, and
   `per_type` uses `np.bincount(y)`, which fails on negative values. So protocol C's 8- and 7-class scores
   need the rows with y < 0 removed before `multiclass` and `per_type` are called. **Decided:** the mask goes
   into `evaluate()` in this interface PR, with a test that `evaluate()` skips y < 0 rows in the 8- and
   7-class scores and counts them as attacks in the binary score.
3. Families without rows (Web, BruteForce, Mirai) need no change: macro-F1 averages only classes with true
   rows and lists the others under `skipped`.

## 6. Quality report (DATA-4 format)

Same top-level sections as `results/data/ciciot2023_quality_v1.json` (`families`, `families_c7m`, `features`,
`settings`, `inputs`, `rows`, `number`, `screen`, `feature_sets`, …), built with `fqml.data.quality`, for CICIoMT2024:
- rows per family and per attack type, overall and per `cic_split`;
- duplicate share per family (rows with an exact copy);
- conflict share (same features, different labels), per family;
- the best 8-class score any model could reach given the conflicts;
- the window-size screen: values of `Number` per family, and the separation of `Number`, `IAT`, `Rate`,
  `Tot sum` between window sizes, as in DATA-4 (feeds DATA-9 and the D9 caveat);
- **cross-split twins (Kareem):** CIC test rows whose feature values also occur in CIC train rows, per type;
- **cross-dataset twins (Nouran, Q5):** for each protocol A fold k = 0–4, CICIoMT2024 rows identical to a
  CICIoT2023 training row of fold k, per family. Key: E0's twin key (PREREG_E0 §2), i.e.
  `fqml.data.quality.feature_set_keys` (the cleaner's `row_hash` over float32 values) on the 35 input
  features (`no_iat_no_number`), in the same order on both datasets. Not `dup_group`, which covers 37
  features. This is protocol C's own leakage check;

**Reading CICIoT2023 for the cross-dataset count:** read only, from the cleaned parquet in
`~/FQML-NIDS-grid/data/interim/ciciot2023_v1/` (Nouran's permission, 4 Dec). Nothing else in that folder,
and never `~/FQML-NIDS-data6` or `~/FQML-NIDS-e0`. How the job sees it: `scripts/workstation/fqml` binds
only `$FQML_REPO` at `/workspace`, and stages `$FQML_REPO/data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet`
to node-local disk when its checksum matches `data/checksums.json`. So the CICIoT2023 file must appear inside
the job's clone at that path: a **hard link** from `~/FQML-NIDS-grid` (same inode, no copy), made with Nouran's OK.
The path is git-ignored.

**The link is read-only and checked (Nouran, review of #87).** A hard link is the same file, so a write through
either path would change the grid's input. So:
1. Before linking, the file is made read-only: `chmod 444` on it. This applies to every link of that inode (the
   grid clone's and every other clone's copy), which only read it.
2. The job records the file's SHA-256 before its first step and again after its last step, and fails if they
   differ or if either does not match `interim/ciciot2023_v1` in `data/checksums.json`.

Who links which file where: section 12.

## 7. Manifests (format `fqml-folds/1`)

### 7.1 Protocol C: `data/folds/ciciomt2024_C.json`
- Protocol A models only (PREREG_E0). The manifest has **one fold** (Q2 below): test = every CICIoMT2024 row
  (both CIC splits), train and validation empty. The runner takes each protocol A fold k's (0–4) model and
  validation block from `data/folds/ciciot2023_A.json`.
- Records `"train_from": "data/folds/ciciot2023_A.json"`.
- **Thresholds (Nouran, review of #87):** the alarm thresholds at 1% and 0.1% FPR are those of the scored model,
  fitted on fold k's **CICIoT2023 validation block** (benign rows), as in its protocol A run. They are never
  fitted on CICIoMT2024 rows.
- **Inputs (Nouran, review of #87):** CICIoMT2024 rows are transformed with fold k's CICIoT2023 DATA-6 settings,
  `results/preprocess/ciciot2023_A_f{k}.json`, exactly as stored. Nothing is refitted on CICIoMT2024 (no new
  clipping bounds, scaling or top 8). With both rules, CICIoMT2024 is only ever tested, once.
- **Families (Nouran, review of #87; PREREG_E0 §1):** the PREREG_E0 comparisons under protocol C use the five
  shared families only (Benign, DDoS, DoS, Recon, Spoofing): the 8- and 7-class scores, attack recall at 1% /
  0.1% FPR and ROC-AUC count Benign and the 13 shared-family attack types (14 labels with Benign: 4 DDoS, 4 DoS
  including the unseen `TCP_IP-DoS-ICMP`, 4 Recon, 1 Spoofing; the label map's 19 labels minus the 5 MQTT ones). **MQTT** (5 types, y = −1) is reported
  **separately, as an extra, binary only**: its detection at 1% and 0.1% FPR, per MQTT type and overall.
  "Mean detection over attack types" under C is the mean over the 13 shared-family attack types (denominator 13;
  Benign is not an attack type and is left out, as in `fqml.eval.metrics.per_type`); the 5 MQTT
  types are listed per type beside it and not averaged in.

**Q2, decided (Nouran, 6 Dec): one fold.** Test = every CICIoMT2024 row, train empty,
`"train_from": "data/folds/ciciot2023_A.json"`. `check_manifest` gets a protocol C rule: train may be empty
when `train_from` is set (the "tested once" rule holds with one fold). The runner scores each A fold's
models on that one test set.

**Q3, decided (Nouran, 6 Dec): run IDs `f0`–`f4` for protocol C**, where the fold field is the protocol A
fold the scored model came from. This gives PREREG_E0 its five paired scores with no new run-ID part. It
changes INTERFACES §5 (2.6.0), so Sheghaf (section 5 owner) approves it too.

### 7.2 FED-8 site manifest (Kareem): one fold
Per attack type, in the row order of section 3 (`[CIC test][CIC train parts]`):
- **test** = the type's CIC test rows (never trimmed);
- **val** = the last 25% of the type's CIC train rows (never trimmed);
- **train** = the rest of the CIC train rows, minus the gaps;
- **gaps** at both boundaries of the train block (test|train and train|val), dropped from train
  (priority test > val > train, as in protocol A).

Resulting shares ≈ 61 / 20 / 18 (train / val / test), close to protocol A's 60 / 20 / 20.

**Built (24 Dec):** `python -m fqml.data.folds build-s`; 5,367,084 train, 1,790,203 validation and 1,614,182 test rows.
Exact twins of a training row on the 35 input features: 13.3% of the test rows and 12.5% of the validation rows, nearly
all in the ICMP, TCP and SYN floods (`results/data/ciciomt2024_S_twins.md`), so scores are also reported without them.

**Q5: which gap cap.** Protocol A's code uses `gap = min(100, max_gap_frac × smallest block of that type)`
with `max_gap_frac = 0.1`. Kareem's numbers use 10% of the type's train rows. For Recon-Ping_Sweep
(740 CIC train rows):

| Rule | val | gap | train (one gap) | train (two gaps) |
|---|---|---|---|---|
| 10% of the smallest block (protocol A's code; val = 185) | 185 | 18 | 537 | 519 |
| 10% of the type's train rows (Kareem's numbers) | 185 | 74 | 481 | 407 |

Big types get the full 100 either way. **Decided (Nouran, 6 Dec): protocol A's code exactly,
`min(100, 10% of the smallest block)`** (gap 18 for Recon-Ping_Sweep). **Confirmed by Kareem** (review of #87).

**Q4: the manifest's protocol name.** INTERFACES 1.2 knows A, B, C and R. This is a new kind (one fold,
CIC split). Proposal: protocol `S` (site), file `ciciomt2024_S.json`. Run-ID parts may not contain `-`.
**Decided (Kareem, review of #87): `S`.** INTERFACES §1.2 and §5 add `S` (fold 0 only, as for R);
`fqml/utils/run_id.py` gains `"S"` in the DATA-8b code PR. The E0 runner and `experiments/fed_final.py`
learn `S` with FED-8 (Kareem), not in this PR. **Changed 24 Dec (Kareem, reviews of #113):** only
`experiments/fed8_two_labs.py` takes `S`; its `local` arm is CICIoMT2024 alone, with the same inputs and learning rate
as the other arms.

`check_manifest` must pass for both files (with the protocol C rule from Q2).

## 8. Job

One Slurm job, after the tests pass:
`sbatch --job-name=ganna-data8b -p cpu --cpus-per-task=2 --mem=6G --time=02:00:00`
(`data8` in the name lets it run next; no `--nice`), `OMP_NUM_THREADS=1`, `FQML_REPO` = Ganna's clone.
Steps: cleaner → `checksums record interim/ciciomt2024_v1` → both manifests → quality report.
Tell Nouran when it is submitted. Estimated 15–25 min, under 2 GB of memory.

## 9. Checks before the PR

- Rows in = 8,775,013 minus NaN/inf rows; per-family totals match D16
  (Benign 230,339 · Spoofing 17,791 · Recon 131,402 · DDoS 5,846,623 · DoS 2,222,205 · MQTT 326,653).
- 37 features, same order as CICIoT2023 v1; the 8 extra columns absent.
- `is_attack` = 0 exactly on Benign rows; `cic_split` row counts = 7,160,831 train / 1,614,182 test.
- Both manifests pass `python -m fqml.data.folds check`.
- `python -m fqml.data.checksums verify interim/ciciomt2024_v1`.
- Cleaner v1 output on its test fixture unchanged.

## 10. Tests

- File-name parser: type, part and split for every one of the 72 names; an unknown name stops the cleaner.
- Label map: all 19 types mapped; MQTT encoding as decided in Q1; `is_attack` correct.
- Order: test files before train parts, parts in order, rows in file order.
- Toy FED-8 manifest: 25% val, gaps from train only, test untrimmed, `check_manifest` passes.
- Toy protocol C manifest passes the new rule; an ordinary manifest with an empty train still fails.
- `evaluate()` with y = −1 rows: they are skipped in the 8- and 7-class scores and counted as attacks in the
  binary score (Nouran, Q1).
- Run ID for protocol C: `f0`–`f4` accepted, fold = the A fold of the model.
- Cross-split and cross-dataset twin counts on a toy pair of datasets.

## 11. Open questions (answers go into this spec before code)

| # | Question | Who |
|---|---|---|
| Q1 | ~~MQTT encoding~~ **Decided:** y = −1, `is_attack` = 1; mask in `evaluate()` plus a test | — |
| Q2 | ~~Protocol C manifest shape~~ **Decided:** one fold, train empty, `train_from`, protocol C rule in `check_manifest` | — |
| Q3 | ~~Run ID for C~~ **Decided:** `f0`–`f4` = the A fold of the model (INTERFACES §5, Sheghaf approves) | — |
| Q4 | ~~FED-8 manifest's protocol name~~ **Decided:** `S`, file `ciciomt2024_S.json` (Kareem, review of #87) | — |
| Q5 | ~~Gap cap~~ **Decided:** protocol A's code, min(100, 10% of the smallest block); confirmed by Kareem | — |
| Q6 | ~~Where the label-map file lives~~ **Answered:** `fqml/data/label_maps/ciciomt2024.yaml`, same format as CICIoT2023's | — |
| Q7 | ~~How the job reads the CICIoT2023 parquet~~ **Decided:** read-only hard link plus a checksum check in the job (sections 6 and 12); Nouran's OK | — |

## 12. After merge

Who links which file where (all on the workstation, account `sheghaf.320230169`; links only, never copies):

| When | Who | File | From | To |
|---|---|---|---|---|
| before the DATA-8b job | Nouran | CICIoT2023 cleaned parquet (`chmod 444` first) | `~/FQML-NIDS-grid/data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet` | the same path in the clone the job runs from (its `FQML_REPO`) |
| before the DATA-8b job | Nouran | CICIoMT2024 raw CSVs (DATA-8a) | `~/FQML-NIDS-grid/data/raw/ciciomt2024/` | the same path in that clone |
| after merge | Nouran | CICIoMT2024 cleaned parquet (`chmod 444`) | `data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet` in the job's clone | the same path in the clone that runs the protocol C scoring |
| after merge | Nouran | the protocol A model files | `~/FQML-NIDS-grid/runs/e0/models/` | `runs/e0/models/` in that clone |

Then DATA-9 (feature stability audit).
