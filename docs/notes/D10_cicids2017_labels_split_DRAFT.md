# D10 (DRAFT, proposal): CICIDS2017 labels and split

**What this file is:** Ganna's working draft of decision D10, in the format of `docs/DECISIONS.md`. It is a
**proposal**, not a decision: nothing here is accepted, and nothing was measured on the CICIDS2017 data (the raw
files are not on this laptop; only their fingerprints are in `data/checksums.json`). When the team accepts it, the
text moves into `docs/DECISIONS.md` and the row D10 leaves "Pending decisions".

**Note:** this is a proposal draft, not a decision. Everything written here is based on `docs/DATASETS.md` (the
CIC-IDS-2017 improved section), `docs/SCOPE.md` and `docs/ABSTRACT_v2.md`. Nothing was measured on the data itself.
Every `{{...}}` and every "Open question" is for Nouran, Kareem or Ganna.

**Status after the team's answers (Nouran and Kareem, 22 Dec).** The team accepts parts 1 to 3 now (the release, dropping
the "attempted" rows, the label map); the owner folds this in for the team to confirm at the sync. **Part 4 (the split)
and part 5 (the reference arm) are not accepted now**: they are settled after DATA-7 has checked whether the row order
in the day files is the capture order (open question 4). The DATA-7 cleaner stays after Gate 1.

**Timing flag.** `docs/ABSTRACT_v2.md` and `docs/SCOPE.md` treat CICIDS2017 as best effort: "cleaner is best effort in
Phase 1 (DATA-7, D10); E0 on it after the core". The DATA-7 cleaner itself is "after Gate 1". `DECISIONS.md` lists D10 as due
**Fri 18 Dec** (Gate 1), so this is a proposal made on the due date, for the team to accept now or defer.

---

## D10 — CICIDS2017 (improved): labels, the "attempted" rows and a time-blocked split for E0

**Date:** {{date}} · **Owner:** Ganna · **Reviewer:** Nouran, Kareem · **Status:** PROPOSED; parts 1 to 3 to be accepted at the sync (answers of 22 Dec), parts 4 and 5 after DATA-7 checks the row order.

**Decision (proposed).**
1. **Release (accepted in the 22 Dec answers).** CIC-IDS-2017 improved (Liu, Engelen et al., CNS 2022; `DATASETS.md`): 5 day files, 2,099,976 rows, 91
   columns, label columns `Label` and `Attempted Category`.
2. **"Attempted" attacks (about 16,000 rows, 0.8%) (accepted in the 22 Dec answers).** Drop them, as `DATASETS.md` already proposes. Reason: an
   attack that did not succeed is neither benign traffic nor a clean example of the attack, so either label would add
   noise. The number of dropped rows per type is recorded in the cleaning report.
3. **Label to family map (accepted in the 22 Dec answers; Infiltration - Portscan goes to PortScan, answered by Nouran and Kareem, open question 1).** As in the `DATASETS.md` table:

   | Native label(s) | Family |
   |---|---|
   | BENIGN | Benign |
   | DoS Hulk, DoS GoldenEye, DoS Slowloris, DoS Slowhttptest, DDoS | DoS/DDoS |
   | Portscan | PortScan |
   | FTP-Patator, SSH-Patator | Brute force |
   | Web Attack - Brute Force, - XSS, - SQL Injection | Web |
   | Botnet | Botnet |
   | Infiltration, Heartbleed | Other (binary task only) |
   | Infiltration - Portscan (71,767 rows) | PortScan |

   Heartbleed (11 rows) and Infiltration (36) are kept whole by the cleaner but are too small for per-class scores; they
   enter the binary task only (the two binary-only types). SQL Injection (13) and XSS (18) stay in Web: they are only too
   small for per-type scores.
4. **Split (not accepted yet: settled after DATA-7 has checked the row order).** The same idea as protocol A (D8a), applied to this dataset: inside every attack type and the benign
   traffic, rows are cut into 5 time blocks with a gap between blocks. {{Gap length: from the D8a rule applied to this dataset; not chosen here.}} This needs the row
   order inside each day file to be the capture order (to be checked, as for CICIoT2023: "row order assumed, not proven").
5. **Reference arm (follows the split; not accepted yet).** Because the plan uses this dataset for comparison with earlier QML-IDS papers, and which split
   those papers use is {{to be checked paper by paper; not verified here}}, E0 also reports a random 80/20 split on the same
   rows, called protocol R (the leakage reference already used on CICIoT2023), labelled as a reference and never as a result of the protocol. Its twin share is reported (D8 twin keys).
6. **What is not proposed.** No protocol C analogue (there is no second capture of the same lab). No protocol B analogue (unseen
   attack types): not in Phase 1 (open question 3).

**Why.**
- The plan uses CICIDS2017 for comparison with earlier QML-IDS papers (`DATASETS.md`, row 3), so the labels must be
  close to what those papers use, while the split must follow the leakage findings of this project (D8, DATA-4).
- Dropping "attempted" rows keeps each family's meaning clean; the alternative (counting them as benign) would put attack
  traffic in the benign class and raise the false-alarm rate of every model.
- The time-blocked split keeps the protocol the same across datasets, so results on CICIDS2017 can be read next to
  protocol A.

**Open questions (not decided here).**
1. **Infiltration - Portscan** (71,767 rows): answered. PortScan (Nouran and Kareem): the model sees the traffic, and D16 also maps by what the attack does.
2. **Features.** CICIDS2017 has 91 columns and none of CICIoT2023's 37 feature names are guaranteed to match. Answer
   (Kareem): a fresh feature selection per fold on CICIDS2017, with the labels, Attempted Category, flow IDs, IP
   addresses, ports, timestamps, day, file and row identifiers never used as inputs, and the timing columns kept
   separately to check order and capture shortcuts. Preprocessing and the mutual-information top 8 are fitted on each
   fold's training rows only, then applied frozen to validation and test.
3. **Protocol B analogue** (hold attack types out whole): not in Phase 1. Most families have one to three types and several are tiny, so holding a type out leaves too little to test on; protocol A plus the random reference (protocol R) is enough for the comparison with published papers.
4. **Order inside the files (decides part 4; checked by DATA-7):** are rows in capture order? If the improved release has a timestamp column, use it; if not,
   say row order is assumed.
5. **Duplicates and conflicts:** the DATA-4 measurement (twins, ceiling) has not been run on CICIDS2017; the twin-share
   and ceiling numbers for this dataset are `{{not measured}}` until it is.
6. **Timing:** accept D10 now and build DATA-7 after Gate 1 (as planned), or defer D10 with DATA-7?

**Revisit if:** the cleaner finds that row order is not the capture order; the "attempted" rows turn out to be a larger
share of a family than 0.8% overall; or the team decides CICIDS2017 is dropped from Phase 1.

---

## Who decides what (for the thread)
- Nouran: questions 1, 3 and 6 (scope and protocol).
- Kareem: question 2 (features, DATA-6 on a new dataset) and the review of the split rule.
- Ganna: the cleaner (DATA-7) once the decision is accepted; the numbers for questions 4 and 5.
