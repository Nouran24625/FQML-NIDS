# Q-5: Published CICIoT2023 results, leakage audits, and federated quantum IDS work

**Status:** for review · **Owner:** Ganna · **Reviewer:** Nouran · **Due:** Wed 9 Dec 2026
**Compiled:** Fri 4 Dec 2026, from the papers' own pages (links at the end). **Updated:** Sun 6 Dec 2026
(QML-IDS checked against the PDF; Neto, Turdalyuly, Li and FQKL re-read).

**Rules used**
- Numbers are copied from the papers as printed. Where a number sits only in a table image we could not read,
  the cell says *not in text*. Nothing is estimated.
- "F1" is written exactly as the paper names it. If the paper does not say macro or weighted, the table says
  *averaging not stated*.
- **Split codes:** `R` random row split (incl. "shuffled then 80/20"); `P` a pre-made train/val/test release
  of unclear origin; `G` duplicate- or group-aware split; `T` capture-time-blocked; `X` train on one
  dataset, test on another. Our protocol A is `T`, protocol C is `X`.
- **[check]** marks an item to confirm against the PDF before this goes into the E0 report.

---

## 1. Published results on CICIoT2023

### 1a. Classical models

| Paper | Task | Split | Model | Reported scores | Notes |
|---|---|---|---|---|---|
| Neto et al., *Sensors* 23(13) 5941, 2023 (dataset paper) | 34-class | `R`: merged, shuffled, 80/20, StandardScaler | RF | acc 0.99164365 · F1 0.714021981 | Same table: DNN acc 0.986118011 · F1 0.672346883; LR F1 0.49388408. Averaging not stated (Section 5.1 defines the metrics per class); acc 0.99 with F1 0.71 points to a class average |
| | 8-class | `R` | RF | acc 0.994368173 · F1 0.71928904 | DNN F1 0.69726491 |
| | 2-class | `R` | RF | acc 0.99680798 · F1 0.965279544 | Adaboost F1 0.956273 |
| Alve et al., QPAIN 2025 (arXiv 2502.04057) | 34 types | `R`? 80/20 of ">1 million" rows; sampling not described | DT | acc 99.56% · F1 99.62% | F1 averaging not stated; RF acc 98.22%, F1 98.24% |
| Turdalyuly et al., CMiGIN'26 (CEUR Vol-4281) | 8-class | `P`: data "provided in train, validation, and test CSV files", "original split was preserved"; cites the CIC page; no split sizes | RF | acc 0.9961 · macro-F1 0.8698 | CIC's page ships no train/val/test split, so the files came from a repackaged release the paper does not name |
| Li, Tao & Qu, *Electronics* 15(12) 2516, 2026 | multiclass (8 families named) | 341,348 / 48,765 / 97,529 rows; how drawn is in supplementary tables not in the text | XGBoost | acc 0.841678 · macro-F1 0.772167 | RF 0.825642 / 0.749090; FT-Transformer 0.809554 / 0.724006 |
| | binary | 420,000 / 60,000 / 120,000, each split class-balanced | FT-Transformer | acc 0.980675 · attack F1 0.980366 | XGBoost "slightly" better; its numbers only in a table image |

**Pattern.** Accuracy is always ≥ 0.98, but the dataset paper's own macro-type F1 for 8 and 34 classes
is about 0.71. Accuracy is carried by the very large DDoS/DoS classes.

### 1b. Quantum and hybrid models on CICIoT2023

| Paper | Task | Split | Model | Reported scores | Notes |
|---|---|---|---|---|---|
| Abreu, Rothenberg & Abelém, "QML-IDS", ISCC 2024 (arXiv 2410.16308) | binary | not described (no sampling, split, qubit or feature count in the paper) | VQC | F1 82.55% (QASM, noise-free), 76.15–78.92% on five IBM backends; Table IV 78.92% | QSVM 84.22% QASM / Table IV 82.40%; QCNN 87.81% QASM / Table IV 82.56%. Each Table IV value is the best of the five IBM backends (checked cell by cell). The paper calls the backends "real quantum computing environments" with the devices' noise models, and its proposal "implemented using noisy backends": whether jobs ran on devices is not stated |
| | binary | | classical (Table IV) | RF 71.95%, SVM 82.7%, CNN 78.52% | RF far below the dataset paper's RF (0.965 binary F1): baselines look under-tuned (see PRIV-6, #86) |
| | 7 attack types | | per-type F1 (Table VII) | e.g. QCNN DoS 96.43, Web 74.56; VQC Web 60.00 | No benign class (7 attack types); backend not stated |
| da Silva et al., *SN Computer Science* 7, art. 842, 2026 | 5-class | `R`: stratified 10% subsample, 70/15/15, seed 42 | ResNet18-VQC (8 qubits, 32 params) | macro-F1 0.781 (frozen) · 0.837 (L4-GA) | Classical twin CDN: 0.774 · 0.840. Paired differences not significant after Holm |

---

## 2. Public leakage and shortcut audits

### 2a. On CICIoT2023

| Audit | What it found (numbers as published) | Relation to our findings |
|---|---|---|
| Mohammed-Baqir, GitHub repo with a manuscript (no title/venue given) | Random split: 44.23% of test rows have an exact twin in training. `IAT` alone separates DDoS from DoS with AUC 0.998 / 0.999; it takes only three values (published; **not reproduced on our data**: our `IAT` has 30,732 distinct values and separates DDoS from DoS at most 0.565, DATA-1b, `docs/notes/iat_and_number.md`). Removing the timing cluster costs XGBoost 0.138 of 34-class macro-F1. **Cross-dataset:** 5-class XGBoost 0.929 / 0.944 within a dataset → 0.331 / 0.337 across CICIoT2023 ⇄ CICIoMT2024 | Already cited in DECISIONS (Phase 0 amendments). Our D8: 61.1% of rows have at least one exact copy anywhere in the file (56.5% is the surplus copies; a different measure from the audit's test-in-training share). Our D9 dropped `IAT`. The cross-dataset drop is the expectation for protocol C |
| Aziz, Makiyah & Oragwu, *Electronics* 15(22) 5421, 2026 (balanced six-class release, 1.8 M rows) | 39.0% exact duplicates; random 80/20 puts an identical copy of 48.6% of test rows in training. RF: macro-F1 0.999 (random) → 0.954 (deduplicated) → 0.842 (also without `IAT`). Full protocol (dedup, no `IAT`, capture-time-blocked 5-fold, nested tuning): best XGBoost macro-F1 0.733 (± 0.098), acc 76.1% | Closest published protocol to our protocol A. Gives an outside reference for "honest" scores |
| Kim, "Beyond Shortcuts…", manuscript 2026 (GitHub) | `IAT` alone: 59.2% macro-F1 over 34 classes. LightGBM macro-F1 85.8 / 85.0 with `IAT` → 71.1 without (−13.8); neural models lose ≤ 0.7 | Same direction as Mohammed-Baqir: trees exploit `IAT`, small neural models barely use it |

### 2b. Related audits on other datasets (method context)

| Audit | Finding |
|---|---|
| Roy & Minu, arXiv 2609.28725, 2026 (CyberFlowIoT-GICAP) | PCAP-disjoint vs random-flow split; random splitting raises attack recall by up to 14 points; host IDs, ports and absolute timestamps act as shortcuts |
| Alkhazaleh et al., IIETA 2026 (CIC IoT-DIAD 2024) | Protocol audit: default sampling and random splits inflate results; corrected protocol released |

### 2c. Audits of QML-IDS claims

| Audit | Finding |
|---|---|
| Gillani et al., arXiv 2608.18155, 2026 (NSL-KDD, UNSW-NB15, CICIDS2017, NF-ToN-IoT-v2; not CICIoT2023) | With tuned classical baselines, best classical ≥ best 8-qubit model on aggregate F1 on all four datasets; the quantum advantage disappears once classical controls get matched front-ends. Names Abreu et al.'s QML-IDS as having under-tuned baselines |
| Fernández-Barrios et al., arXiv 2610.35235, 2026 | Rebuilds FPR/TPR from confusion matrices in published QML-IDS papers; some results turn out to be training-set or test-adjusted numbers; concludes they do not establish quantum advantage |

---

## 3. Published federated quantum IDS work

| Paper | Setting | Data | Result as published |
|---|---|---|---|
| Abou El Houda, Moudoud, Brik & Adil, *IEEE Trans. Consumer Electronics* 70(4) 7121–7128, 2024 ("QFL-IDS") | Quantum federated learning IDS for consumer networks | **Not read:** paywalled (IEEE Xplore), and nobody on the team has access (6 Dec) | Not read. The QFL survey (arXiv 2508.15998, ref. [54]) only says it reports better detection accuracy and efficiency than existing IDS methods |
| Chaudhary, Rajasegarar & Pokhrel, arXiv 2603.22366, 2026 | Quantum federated autoencoder, anomaly detection | Their own IoT testbed | Detection "statistically indistinguishable" from centralised quantum training |
| Chen, Chen, Liu & Leung, "Federated Quantum Kernel Learning (FQKL)", arXiv 2511.02301, 2025 | Federated quantum kernels (Fed-QSVM), up to 10 qubits | Two synthetic time-series datasets (periodic, parity of phase); no NIDS dataset | No numbers in the text, only plots; all methods above 0.9 accuracy on the periodic set. Not comparable with NIDS results |
| Akdi, Yalçınkaya & Işık, "QFLIDS", GitHub (https://github.com/ibo-akdi/QFLIDS), manuscript in preparation for *Engineering Perspective* (not peer-reviewed) | Fixed 4-qubit quantum fidelity kernel + rank-16 Nyström features + simulated federated linear classifier; 3 clients in one process, Dirichlet α = 1.0 in the non-IID run | **CICIoT2023**, nine attack classes; quota samples of 600 / 1,000 / 5,000 rows per class, seeds 42 / 123 / 2026; row-level overlap checks only (README: no event identifier, so not event-level independent); preprocessing fitted centrally | Federated macro-F1 0.250 vs 0.181 for the central Nyström SVC (tuned 300-step budget); the fixed quantum kernel is "on par with a classical RBF kernel"; no quantum advantage claimed |
| Chaudhary, Rajasegarar & Pokhrel, survey, arXiv 2509.21389, 2025 | Survey of FL + QML for NIDS, incl. QFL | — | Background; lists further QFL frameworks |

**Dataset paper for protocol C.** Dadkhah et al., 2024, the CICIoMT2024 dataset paper (WiFi/MQTT captures, same laboratory as CICIoT2023); cited by the AI/QML chapter and used by DATA-8a and D16 (`results/data/ciciomt2024_d16.md`). Add the full reference (journal, volume, DOI) from the paper's own page.

**Gap (searched again 6 Dec):** we found no **peer-reviewed** federated quantum IDS evaluated on CICIoT2023 or
CICIoMT2024, and none with a capture-time-blocked split. One manuscript in preparation (QFLIDS, above) runs a
federated quantum-kernel model on sampled CICIoT2023 rows with row-level overlap checks only. The project rule
bans "first" claims, so word it as "we found no…" and cite QFLIDS.

**Related, not federated:** Ciuonzo et al., arXiv 2611.32314, 2026: hybrid QML (5 qubits, amplitude and angle
embedding) on CICIoMT2024, Edge-IIoT and IoT-NIDD with stratified 5-fold CV; the quantum model trails a
CNN+LSTM by up to 3% F1 on full data. One of few QML papers on CICIoMT2024 (protocol C's dataset).

---

## 4. What this means for E0 (for the report)

1. Published CICIoT2023 accuracies near 0.99 come from random row splits (`R`). The dataset paper's own
   8- and 34-class F1 is about 0.71.
2. With duplicates, `IAT` and capture-time order handled (closest to our protocol A), the published reference
   is macro-F1 ≈ 0.73 (six classes, XGBoost; Aziz et al. 2026). This is the expected direction, not a number to match: Aziz uses a balanced six-class release, we use eight families on the full data.
3. Cross-dataset (protocol C), the published reference is a fall from ≈ 0.93 to ≈ 0.33 5-class macro-F1
   (5-class XGBoost; Mohammed-Baqir). This is the expected direction, not a number to match: E0's protocol C scores the five shared families with our own models.
4. QML-IDS papers on CICIoT2023 report F1 ≈ 0.79–0.88 binary with classical baselines below the dataset
   paper's own RF; independent audits find no advantage once baselines are tuned. Our MatchedMLP, RFF and
   XGBoost controls address exactly this.

## 5. Still to check before review

- Neto et al.: whether "F1" in Table 6 is macro-averaged (the low recall/precision suggests so).
- ~~Turdalyuly et al.~~: done 6 Dec: the paper does not name the release (cites the CIC page only).
- Li et al.: how the subsets were drawn is in supplementary tables (not in the article text); class count looks like 8 (families named), table cut off.
- ~~QML-IDS~~: done 6 Dec from the PDF: sampling, split and qubit count are not in the paper; Table IV is the best of five IBM backends.
- QFL-IDS (Abou El Houda et al.): dataset and numbers. Paywalled; no team access (6 Dec). Fill in if anyone gets the PDF.
- ~~One more search for FL + QML on CICIoT2023 / CICIoMT2024~~: done 6 Dec; found QFLIDS (manuscript in preparation).

## Sources
- Neto et al. 2023: https://mdpi.com/1424-8220/23/13/5941
- Alve et al. 2025: https://arxiv.org/pdf/2502.04057v3
- Turdalyuly et al. 2026: https://ceur-ws.org/Vol-4281/paper01.pdf
- Li, Tao & Qu 2026: https://www.mdpi.com/2079-9292/15/12/2516
- Abreu et al. 2024 (QML-IDS): https://arxiv.org/html/2410.16308v1
- da Silva et al. 2026: https://link.springer.com/article/10.1007/s42979-026-05444-0
- Mohammed-Baqir audit: https://github.com/Mohammed-Baqir/Deep-Network-Intrusion-Detection-through-Data-Engineering
- Aziz, Makiyah & Oragwu 2026: https://www.mdpi.com/2079-9292/15/22/5421
- Kim 2026: https://github.com/homyungkim/leakage-aware-iiot-ids
- Roy & Minu 2026: https://arxiv.org/pdf/2609.28725
- Alkhazaleh et al. 2026: https://www.iieta.org/node/24492
- Gillani et al. 2026: https://arxiv.org/pdf/2608.18155
- Fernández-Barrios et al. 2026: https://arxiv.org/pdf/2610.35235
- Abou El Houda et al. 2024: https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_ieee_primary_10679217
- Chaudhary et al. 2026 (QFL autoencoder): https://arxiv.org/html/2603.22366v1
- Akdi et al., QFLIDS (manuscript in preparation): https://github.com/ibo-akdi/QFLIDS
- QFL survey citing QFL-IDS (ref. [54]): https://arxiv.org/pdf/2508.15998
- FQKL 2025: https://arxiv.org/html/2511.02301v1
- Chaudhary et al. 2025 (survey): https://arxiv.org/abs/2509.21389v1
- Dadkhah et al. 2024 (CICIoMT2024 dataset paper; the CIC dataset page links the paper): https://unb.ca/cic/datasets/iomt-dataset-2024.html
- Ciuonzo et al. 2026: https://arxiv.org/pdf/2611.32314
