# Related work — draft (Ganna)

**Status:** first draft of chapter 2, 31 Dec 2026. Sections 1–4 rest on the table of published results (Q-5,
`docs/notes/Q-5_published_results.md`) and the survey errata (PRIV-6).
- **Numbers** are copied from the papers as Q-5 records them. Where a paper does not say how F1 is averaged, the text
  says so.
- **References** marked † still need a check of the full entry (authors, title, pages) before submission.
- **To check by the owner of each area:** section 3 (Nouran), section 4 (Kareem), section 5 (Sheghaf).

---

## 1. Published results on CICIoT2023, and why they are hard to compare

CICIoT2023 (Neto et al., 2023) is a widely used dataset for intrusion detection in IoT networks. Table 2.1 lists
published results with the way each paper split its data.

**Table 2.1.** Published results on CICIoT2023. Split: R = random rows; P = prepared files of unclear origin;
T = blocks of capture time.

| Paper | Task | Split | Model | Accuracy | F1 |
|---|---|---|---|---:|---:|
| Neto et al., 2023 | 34 classes | R | Random Forest | 0.992 | 0.714 (averaging not stated) |
| Neto et al., 2023 | 8 classes | R | Random Forest | 0.994 | 0.719 (averaging not stated) |
| Neto et al., 2023 | binary | R | Random Forest | 0.997 | 0.965 (averaging not stated) |
| Alve et al., 2025† | 34 types | R, sampling not described | Decision Tree | 0.996 | 0.996 (averaging not stated) |
| Turdalyuly et al., 2026† | 8 classes | P | Random Forest | 0.996 | 0.870 (macro) |
| Li et al., 2026† | multiclass | not described in the article text | XGBoost | 0.842 | 0.772 (macro) |
| Aziz et al., 2026 | 6 classes | T, duplicates and `IAT` removed | XGBoost | 0.761 | 0.733 (macro) |

Two things stand out. First, accuracy hides the hard part. In the dataset paper, accuracy is above 0.99 while the F1
for 8 and 34 classes is about 0.72 and 0.71, because floods make up most of the rows. Second, the score depends on the
split. The study with the strictest protocol reports the lowest macro-F1. The tasks and samples differ between the
papers, so the table shows a direction and not a ranking.

## 2. Leakage, shortcuts and label errors

**The general problem.** Arp et al. (2022) studied 30 papers from top security conferences and showed that common
mistakes in the design and evaluation of learning-based systems lead to unrealistic results. For intrusion detection
datasets, Liu et al. (2022) found errors in the attack execution, the feature generation, the documentation and the
labels of CIC-IDS-2017 and CSE-CIC-IDS-2018, and showed that these errors can undermine published results.

**Leakage on CICIoT2023.** Two audits measured how many test rows have an identical copy in training under a random
split: 44.2% (Mohammed-Baqir†) and 48.6% on a balanced six-class release (Aziz et al., 2026). In the second study, the
macro-F1 of a Random Forest fell from 0.999 with a random split to 0.954 without duplicates, and to 0.842 when `IAT`
was also removed.

**Shortcut features.** The same studies, and Kim (2026†), report that `IAT` carries information about the recording:
LightGBM lost 13.8 points of macro-F1 over 34 classes without it, while small neural models lost at most 0.7. We could
not reproduce the finding that `IAT` has only a few values on the per-capture files (chapter 3, section 5). We found a
different shortcut in the same data, the packet-window size `Number`. Noura and Salman (2026a) name both columns as
recordings of the setup: `Number` in CICIoT2023 and `IAT` in CICIoMT2024.

**Transfer to another dataset.** Mohammed-Baqir† trained XGBoost on one of CICIoT2023 and CICIoMT2024 and tested on the
other. The 5-class macro-F1 fell from 0.929 and 0.944 within a dataset to 0.331 and 0.337 across them. This is the
closest published reference for our protocol C.

**Label errors.** Noura and Salman (2026a, preprint) rebuilt CICIoT2023 and CICIoMT2024 from the packet captures. The
published label is the name of the capture file. In 14 of 33 and 2 of 18 attack captures, most packets belong to
records that their rules assign to the ordinary traffic of other devices. Chapter 3, section 9.3, compares this with
our cleaning.

**What we take from this.** Chapter 3 measures duplicates, conflicts and shortcuts on our own copy of the data. Every
score in this thesis is based on a split by capture order, by attack type or by dataset. Random splits appear only as
a reference for how much they inflate the score.

## 3. Quantum machine learning for intrusion detection

**Published models.** QML-IDS (Abreu et al., 2024) compares three quantum models with classical ones on three
datasets. On CICIoT2023, for the binary task, it reports F1 values of 78.92% for a variational circuit, 82.40% for a
quantum SVM and 82.56% for a quantum convolutional network, against 82.70% for a classical SVM, 78.52% for a CNN and
71.95% for Random Forest. Three points limit what can be concluded:

- The paper does not describe the split, the sampling or the number of qubits used.
- Each quantum value is the best of five IBM backends, while each classical model has a single value.
- Its Random Forest is far below the one in the dataset paper (binary F1 of 0.965), so the classical side may not have
  been tuned.

da Silva et al. (2026) put an 8-qubit circuit with 32 parameters on top of a ResNet18 and compare it with the same
network topped by a classical block of the same width, on a stratified 10% sample of CICIoT2023 with five classes. The
macro-F1 is 0.781 against 0.774 with frozen layers and 0.837 against 0.840 in a second configuration. The paired
differences are not significant after correction. XGBoost has the highest macro-F1 of all their models. Ciuonzo et al.
(2026) test hybrid models with 5 qubits on CICIoMT2024 and two other IoT datasets; the quantum model trails a
classical network by up to 3% F1 on the full data.

**Audits of the claims.** Gillani et al. (2026) tuned the classical baselines on four intrusion detection datasets,
CICIoT2023 not among them. The best classical model was at least as good as the best 8-qubit model on all four, and
they name QML-IDS as a case of under-tuned baselines. Two quantum results survive their false-discovery-rate
correction: a quantum-kernel SVM beats its random-feature surrogate on AUPRC and ROC-AUC, and a 4-qubit hybrid detects
more attacks than the best classical model at 1% false alarms on NSL-KDD. The second does not survive the stricter
Holm correction. Fernández-Barrios et al. (2026) rebuilt false-alarm and detection rates from the confusion matrices
of published papers. Only 5 of the 21 included articles gave enough to rebuild these rates (24 operating points), and
some of the results turned out to be adjusted on the test data or measured on training data.

**What theory says.** Schuld et al. (2021) showed that a circuit that encodes its inputs by rotations computes a
Fourier series, whose frequencies are set by the encoding. Landman et al. (2023) used this to approximate such
circuits with classical random Fourier features. A quantum model should therefore be compared with a classical model
of the same function class, and not only with a neural network.

**What we take from this.** Our comparison uses classical models of the same size, a random Fourier feature model
built from the circuit's own frequencies, the same tuning budget for every model, and rules written before the results
(chapter 4).

## 4. Federated learning, attacks and privacy

**Federated learning.** In federated averaging, each site trains on its own data and sends only model weights to a
server, which averages them (McMahan et al., 2017). Its weak point is data that differs between sites (Hsu et al.,
2019). This is the normal case in intrusion detection, where each site sees different attacks.

**Malicious sites.** A site can poison the shared model by changing its labels (Tolpegin et al., 2020) or its update
(Bagdasaryan et al., 2020). Robust rules replace the average by a coordinate-wise median or a trimmed mean (Yin et
al., 2018). Fang et al. (2020) showed that attacks designed against such rules can still succeed.

**Federated intrusion detection on these datasets.** Noura and Salman (2026b, preprint) train a multilayer perceptron
across CICIoT2023, CICIoMT2024 and CIC IIoT 2025, with each testbed as one or more sites, and score it on a time-block
split. With six sites, federated averaging followed by one local epoch matches the sites' own models on average
(macro-F1 0.928 against 0.929), but not on every testbed. One site that flips the sign of its update lowers federated
averaging from 0.909 to 0.538 on the honest sites. The study has no quantum model.

**Privacy.** Model updates can reveal information about the training data (Zhu et al., 2019). DP-SGD limits what a
model can reveal about a single record, by clipping gradients and adding noise (Abadi et al., 2016). Membership
inference attacks measure what still leaks (Yeom et al., 2018; Carlini et al., 2022).

**Federated quantum models.** Chen and Yoo (2021) trained hybrid quantum–classical models in a federation and reported
accuracy close to central training. For intrusion detection, a survey (Chaudhary et al., 2025) maps the field. The
published work that we found is small:

- Abou El Houda et al. (2024†) propose a federated quantum IDS for consumer networks. We had no access to the paper
  and do not report its results.
- Chaudhary et al. (2026, preprint) train a federated quantum autoencoder for anomaly detection on their own IoT
  testbed. They describe its detection as statistically indistinguishable from central quantum training, on three
  routers and without reporting a test.
- QFLIDS (Akdi et al.†, a manuscript that is not peer-reviewed) uses a fixed 4-qubit kernel on samples of CICIoT2023
  with three clients. The macro-F1 is 0.250 for a federated linear classifier and 0.181 for a central SVC on the same
  kernel features. The authors claim no quantum advantage.

## 5. Protecting the messages of a federation

**Why now.** Updates sent over a network protected only by classical key exchange can be recorded today and decrypted
later by an attacker with a large quantum computer. In August 2024 NIST published the first post-quantum standards,
among them ML-KEM for key exchange (FIPS 203) and ML-DSA for signatures (FIPS 204).

**Cost in ordinary protocols.** For TLS 1.3, Sikeridis et al. (2020) found that at least two post-quantum signature
schemes were practical for time-sensitive applications. Paquin et al. (2020) found that packet loss above about 3–5%
hurts schemes that need many packets, and that network latency hides most of the extra computation. Both studies used
candidates from before the final standards.

**Post-quantum federated learning.** PQ-FLCom (Castiglione et al., 2026) adds ML-DSA-87 signatures, ML-KEM-512 and
AES-256-GCM to a federation built with Flower. It is tested on image data, against an attacker who changes updates on
the network; eavesdropping was not simulated. On Tiny ImageNet, when the signs of the updates of 30% of the clients are
flipped on the way, training fails without protection and reaches about 75% accuracy with signatures, because changed
updates are rejected. Its key exchange is ML-KEM-512 alone. Ours is a hybrid of ML-KEM-768 and X25519, designed to stay
closed if only one of the two is broken. This is the main difference from our channel. PQS-BFL (Commey and Crosby,
2025, preprint) signs updates with ML-DSA-65 and records them on a simulated blockchain, but does not encrypt them;
signing takes about 0.65 ms on average. A signature has 3,309 bytes.

**What this means for small models.** In both studies the models are large compared with ours: about 21,800 parameters
and more in PQS-BFL, and a ResNet in PQ-FLCom. A model with 59 to 127 parameters has only a few hundred bytes of
weights, less than a single signature. The relative cost must therefore be measured again for such models, which
chapter 6 does. A signature also proves only who sent an update, not that the update is honest. That is the subject of
the attack experiments in chapter 5.

## 6. The gap this thesis addresses

Table 2.2 compares the closest work with this thesis.

**Table 2.2.** What the closest work covers, as far as the text we could read shows.

| Work | CICIoT2023 or CICIoMT2024 | Split by capture order | Quantum against same-size classical | Federated | Post-quantum channel |
|---|---|---|---|---|---|
| Aziz et al., 2026 | yes | yes | no | no | no |
| Noura and Salman, 2026a | both | yes | no | no | no |
| Noura and Salman, 2026b | both | yes (time blocks) | no | yes | no |
| QML-IDS, 2024 | yes | not described | no | no | no |
| da Silva et al., 2026 | yes | no | classical twin | no | no |
| QFLIDS† | yes | no | kernel against RBF kernel | yes | not stated |
| PQ-FLCom, 2026 | no | — | no | yes | yes |
| PQS-BFL, 2025 | no | — | no | yes | signatures only |
| **This thesis** | both | yes | yes | yes | planned |

We found no peer-reviewed federated quantum intrusion detector evaluated on CICIoT2023 or CICIoMT2024, and none with a
split by capture time (last search 6 Dec 2026). This is a statement about what we found, not a claim to be first.

The contribution of this thesis is therefore not a new record score. It is a test with rules fixed in advance: the
same data, splits and tuning budget for quantum and classical models, and separate experiments on federated training,
attacks, record privacy and the cost of a post-quantum channel.

---

## References

**Checked on the paper's or publisher's page, or already in the chapter 5 draft**
- E. C. P. Neto, S. Dadkhah, R. Ferreira, A. Zohourian, R. Lu, A. A. Ghorbani. CICIoT2023: a real-time dataset and
  benchmark for large-scale attacks in IoT environment. *Sensors* 23(13), 5941, 2023.
- D. Arp, E. Quiring, F. Pendlebury, A. Warnecke, F. Pierazzi, C. Wressnegger, L. Cavallaro, K. Rieck. Dos and don'ts
  of machine learning in computer security. *USENIX Security* 2022, pp. 3971–3988.
  https://www.usenix.org/conference/usenixsecurity22/presentation/arp
- B. Aziz, E. H. Makiyah, U. Oragwu. Leakage-controlled attack classification with cyber kill chain stage mapping for
  IoT devices in SOHO environments. *Electronics* 15(22), 5421, 2026. https://www.mdpi.com/2079-9292/15/22/5421
- L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen. Error prevalence in NIDS datasets: a case study on CIC-IDS-2017
  and CSE-CIC-IDS-2018. *IEEE CNS* 2022. https://doi.org/10.1109/CNS56114.2022.9947235
- H. N. Noura, O. Salman. IoT-PRISM: CICIoT2023, CICIoMT2024 and CIC IIoT 2025 rebuilt from their packet captures, with
  sender-derived labels, leakage-controlled splits and flow features for intrusion detection. arXiv:2612.10484, 2026
  (2026a in the text).
- H. N. Noura, O. Salman. When does federated intrusion detection help? Personalisation and robust aggregation under
  cross-testbed heterogeneity. arXiv:2612.13972, 2026 (2026b in the text).
- Abreu, Rothenberg, Abelém. QML-IDS: quantum machine learning intrusion detection system. *IEEE ISCC* 2024.
  arXiv:2410.16308.
- R. Fernández-Barrios, I. Pastor-López, A. González-Santocildes, P. García Bringas. Reconstructing false alarm and
  detection rates in quantum machine learning for intrusion detection. arXiv:2610.35235, 2026.
- M. Schuld, R. Sweke, J. J. Meyer. The effect of data encoding on the expressive power of variational quantum machine
  learning models. *Physical Review A* 103, 032430, 2021. arXiv:2008.08605.
- J. Landman, S. Thabet, C. Dalyac, H. Mhiri, E. Kashefi. Classically approximating variational quantum machine
  learning with random Fourier features. *ICLR* 2023. arXiv:2210.13200.
- S. A. Gillani, M. S. A. Baig, S. M. Shah, A. Ali, H. Siddiqui. How quantum is the advantage? A fair, calibration- and
  noise-aware benchmark and attribution audit of quantum machine learning for network intrusion detection.
  arXiv:2608.18155, 2026.
- D. Ciuonzo, I. Guarino, A. Nascita, A. Pescapè, V. Spadari. Operationalizing quantum machine learning for IoT network
  intrusion detection. arXiv:2611.32314, 2026.
- D. Chaudhary, S. Rajasegarar, S. R. Pokhrel. Modeling quantum federated autoencoder for anomaly detection in IoT
  networks. arXiv:2603.22366, 2026.
- R. C. C. da Silva, F. R. P. Mahlow, R. Scherer, F. F. Fanchini, J. P. Papa, K. A. P. da Costa. Hybrid
  quantum-classical intrusion detection under severe class imbalance: a controlled comparison with a classical
  counterpart. *SN Computer Science* 7, 842, 2026. https://link.springer.com/article/10.1007/s42979-026-05444-0
- L. Zhu, Z. Liu, S. Han. Deep leakage from gradients. *NeurIPS* 2019. arXiv:1906.08935.
- S. Y.-C. Chen, S. Yoo. Federated quantum machine learning. *Entropy* 23(4), 460, 2021.
- D. Chaudhary, S. Rajasegarar, S. R. Pokhrel. Towards adapting federated & quantum machine learning for network
  intrusion detection: a survey. arXiv:2509.21389, 2025.
- D. Sikeridis, P. Kampanakis, M. Devetsikiotis. Post-quantum authentication in TLS 1.3: a performance study. *NDSS*
  2020.
- C. Paquin, D. Stebila, G. Tamvada. Benchmarking post-quantum cryptography in TLS. *PQCrypto* 2020.
  https://eprint.iacr.org/2019/1447
- A. Castiglione, V. Loia, M. Nappi, C. Pero, M. Polsinelli. PQ-FLCom: post-quantum secure communication for industrial
  federated learning. *Internet of Things* 38, 101994, 2026. https://doi.org/10.1016/j.iot.2026.101994
- D. Commey, G. V. Crosby. PQS-BFL: a post-quantum secure blockchain-based federated learning framework.
  arXiv:2505.01866, 2025.
- NIST. FIPS 203, Module-lattice-based key-encapsulation mechanism standard, and FIPS 204, Module-lattice-based digital
  signature standard. August 2024.
- McMahan et al., 2017; Hsu et al., 2019; Yin et al., 2018; Tolpegin et al., 2020; Bagdasaryan et al., 2020; Fang et
  al., 2020; Abadi et al., 2016; Yeom et al., 2018; Carlini et al., 2022: full entries in
  `docs/thesis/CHAPTER_attacks_defences_draft.md`.

**† Links from Q-5; full entry to be completed**
- Alve et al., QPAIN 2025: https://arxiv.org/pdf/2502.04057v3
- Turdalyuly et al., CMiGIN 2026: https://ceur-ws.org/Vol-4281/paper01.pdf
- Li, Tao, Qu, *Electronics* 15(12), 2516, 2026: https://www.mdpi.com/2079-9292/15/12/2516
- Mohammed-Baqir, repository with manuscript:
  https://github.com/Mohammed-Baqir/Deep-Network-Intrusion-Detection-through-Data-Engineering
- Kim, manuscript, 2026: https://github.com/homyungkim/leakage-aware-iiot-ids
- Abou El Houda, Moudoud, Brik, Adil, *IEEE Transactions on Consumer Electronics* 70(4), 7121–7128, 2024 (not read)
- Akdi, Yalçınkaya, Işık, QFLIDS: https://github.com/ibo-akdi/QFLIDS
