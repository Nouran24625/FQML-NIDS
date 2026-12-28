# IAT, Number and the packet-window shortcut in CICIoT2023

**Task:** IAT-DOC · **Author:** Ganna · **Reviewer:** Kareem · **Date:** 4 Dec 2026 · **For:** the data chapter
**Evidence:** D9 and its Number addition (`docs/DECISIONS.md`), DATA-4 and DATA-1b
(`results/data/ciciot2023_quality_v1.md`), Checkpoint 1

## 1. How a CICIoT2023 row is made

A row is not a flow. The dataset authors computed features per packet and averaged them over a fixed window
of packets: **100 packets** for every DDoS, DoS and Mirai type, **10 packets** for benign traffic and the
Recon, Web, BruteForce and Spoofing types (Neto et al. 2023, Section 4). The authors chose the window per
attack, to keep the flood files small. It is a recording setting, not a property of the traffic. A deployed
sensor runs one extractor with one window size for all traffic.

## 2. `Number` records the window size (dropped)

- `Number` is 100 in 99.1–99.9% of the rows of every 100-packet attack type and 10 in 99.9–100% of the other
  families' rows. Alone it separates the two window sizes perfectly (separation 0.999) and separates no two
  families that share a window size (at most 0.004) (DATA-4 §5).
- Even DDoS-SlowLoris, a slow, low-volume attack, sits at 100 in 99.7% of its rows. So the value follows how
  CIC recorded the attack, not how much traffic the attacker sent.
- **Security reading:** a model that uses `Number` learns the rule "100-packet window = attack". In
  deployment `Number` is the same for all traffic, so the rule disappears.
- **Measured effect** (Checkpoint 1's XGBoost, fold 0, validation): without `Number`, protocol A 8-class
  macro-F1 moves 0.607 → 0.587, but detection of **unseen** attack types under protocol B at 1% false alarms
  falls **0.980 → 0.519**. Checkpoint 1's 98.7% unseen-type detection was mostly this shortcut.
- **Decision:** `Number` is never a model input (D9 addition). Dropping it merges no rows, so every ceiling
  and twin share is unchanged.

## 3. `IAT`: the published finding did not replicate on our files (dropped anyway)

- **What the audits report.** Mohammed-Baqir: `IAT` takes only three values tied to the capture campaign
  and alone separates DDoS from DoS (AUC 0.998). Aziz et al. (2026): Random Forest macro-F1 falls 0.954 →
  0.842 when `IAT` is removed from deduplicated data. Kim (2026): `IAT` alone gives 59.2% macro-F1 over 34
  classes; LightGBM loses 13.8 points without it.
- **What we found (DATA-1b, the per-capture CSVs):** a median of **30,732 distinct `IAT` values per file**
  (1,251–258,463). Its values look like real inter-arrival times: median 0.1 ms in the 100-packet families
  and 6.8 ms in the others, which fits floods sending packets fast. Between families with the same window
  size, including DDoS vs DoS, it separates at most 0.565, not 0.998.
- The audits most likely used other releases of the same capture (the merged CSVs or derived subsets)
  [check which release each audit used].
- **Decision (D9):** `IAT` is still never a model input, because removing it costs nothing we can measure
  (8-class macro-F1 within 0.003 in every split) and published work ties it to the capture setup. D9's
  reason should cite DATA-1b rather than the audit alone.
- `IAT` also cannot confirm row order: it decreases somewhere inside every file, and the ranges of
  consecutive numbered files never follow each other. Protocol A therefore rests on two assumptions the
  CSVs cannot check (rows inside a file and file numbers follow recording order). The gap test supports it
  (0.571 / 0.575 / 0.576 with gaps of 0 / 100 / 1,000 rows), and the data chapter states both as a limitation.

## 4. What stays, and the limitation

| Feature | Separates 100 vs 10 | Separates families with the same window (mean / max) | Status |
|---|---:|---:|---|
| `Number` | 0.999 | 0.001 / 0.004 | Dropped |
| `IAT` | 0.826 | 0.309 / 0.565 | Dropped (D9) |
| `Rate` | 0.810 | 0.306 / 0.560 | Kept, named as a limitation |
| `Tot sum` | 0.778 | 0.290 / 0.798 | Kept, named as a limitation |

- `Rate` and `Tot sum` also carry traffic information: they separate families that share a window size.
  Under the shortcut rule fixed on 3 Dec before the check was read, a feature is dropped only if (1) alone it
  separates the 100- vs 10-packet windows with a score of at least 0.90 (`Number`: 0.999) **and** (2) removing
  it lowers unseen-type detection at 1% FPR under protocol B by at least 0.10 while protocol A 8-class
  macro-F1 changes by at most 0.03. Part (1) fails for both (separation 0.778 and 0.810, below 0.90). Part (2)
  fails too: with the top 8, protocol B falls by ≥ 0.10 without them, but protocol A also falls by more than
  0.03 (−0.070 without `Tot sum`, −0.080 without both), so they carry real traffic information. Both stay.
- **Limitation for the E0 report:** with the top 8 features, unseen-type detection under protocol B
  depends on these two volume features: 0.974 → 0.787 without `Tot sum` → 0.492 without both (fold 0,
  validation). With all 35 features it does not (0.459 → 0.466).
- `Time_To_Live` stays out (D8): in the floods it is exactly 64, the default starting TTL of Linux systems,
  in 52–80% of rows, so it identifies the attacker machines in the lab, not the attack.

## 5. Consequences

- Models see **35 features**: the 37 of cleaner v1 minus `IAT` and `Number`. DATA-6 picks the top 8 from them.
- E0 results under protocol B are expected far below Checkpoint 1's 98.7%.
- Protocol C (train on CICIoT2023, test on CICIoMT2024) and DATA-9 test which features carry over to another
  capture campaign. The audit's cross-dataset drop (5-class macro-F1 about 0.93 → 0.33) is the outside
  reference.

**Sources.**
- Neto et al., *Sensors* 23(13) 5941, 2023: https://www.mdpi.com/1424-8220/23/13/5941
- Mohammed-Baqir audit: https://github.com/Mohammed-Baqir/Deep-Network-Intrusion-Detection-through-Data-Engineering
- Aziz, Makiyah & Oragwu, *Electronics* 15(22) 5421, 2026: https://www.mdpi.com/2079-9292/15/22/5421
- Kim 2026: https://github.com/homyungkim/leakage-aware-iiot-ids
- Our evidence: `docs/DECISIONS.md` (D8, D8a, D9), `results/data/ciciot2023_quality_v1.md` (DATA-4 §5–7),
  `results/checkpoint1_no_number.json`
