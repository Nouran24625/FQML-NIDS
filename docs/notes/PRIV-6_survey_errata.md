# PRIV-6: Survey errata

**Task:** PRIV-6 · **Author:** Ganna · **Reviewer:** Nouran · **Date:** 6 Dec 2026 · **Due:** Fri 11 Dec
**Survey checked:** *Federated Quantum Machine Learning for Network Intrusion Detection: A Survey* (Faraj, Mohamed,
Ahmed, Zaghloul, Elsagheer), 50-page version shared on 6 Dec 2026.
**Source checked against:** Abreu, Rothenberg & Abelém, *QML-IDS: Quantum Machine Learning Intrusion Detection
System*, IEEE ISCC 2024, arXiv:2410.16308v1 (survey reference [12]). Every number below was checked against
the arXiv PDF on 6 Dec 2026.

The three items in the plan come first, then smaller items found on the way. Each item gives where it is, what is
wrong, and a proposed fix. Items marked **[check]** still need a second look before the errata are final.

---

## 1. Table III: the NIDS definition is the HIDS definition

**Where:** Table III (p. 7), row "NIDS".

**Problem:** the row describes an IDS that analyzes host information (application calls, logs, processes, file
changes). That is a host-based IDS. The next row (HIDS) says almost the same thing. The survey's own text defines
NIDS correctly as monitoring network traffic (Section III-A, p. 6; Section III-A4, p. 8; Section IV-A4, p. 14).

**Fix:** replace the NIDS definition with:
> An IDS deployed at network points (border routers, switch span ports, gateways) that analyzes the packets and flows
> crossing a network segment to identify malicious activity, policy violations, or unauthorized access.

## 2. QGAN: Section IX-B contradicts Section VI

**Where:**
- Section VI-B4 (p. 30), Table XXV (p. 31), Section VI-D opening paragraph and VI-D1 (p. 31), and Section VI-D5
  (p. 32) present QGAN-IDS (Cirillo and Esposito [107]) as direct IDS evidence: NSL-KDD, binary task, 3–6 qubits,
  simulation, best F1 0.9384.
- Section IX-B (p. 44), last two sentences, says no reviewed QML-IDS study evaluates QGAN-based intrusion
  detection, so QGANs remain an adjacent model class.

**Problem:** both cannot be true. Section VI is right: [107] is a reviewed QGAN-based IDS study.

**Fix:** replace the last two sentences of Section IX-B with:
> Only one reviewed study evaluates QGAN-based intrusion detection (QGAN-IDS [107]: NSL-KDD, binary task, ideal
> simulation, no matched classical GAN baseline). QGAN evidence is therefore a single-study result and is not yet
> comparable with the VQC, QSVM and QCNN results above.

## 3. QML-IDS F1 values against Abreu et al. [12]

### 3a. The numbers in Table XXIX are correct
All nine quantum values in Table XXIX (p. 41) equal Abreu et al.'s Table IV (binary F1): UNSW-NB15 88.10 / 87.90 /
87.32, CIC-IDS-2017 94.78 / 94.40 / 95.60, CICIoT2023 78.92 / 82.40 / 82.56 (VQC / QSVM / QCNN). The classical values
quoted in Section VI-D (CNN 86.72 on UNSW-NB15, SVM 93.78 on CIC-IDS-2017, SVM 82.70 on CICIoT2023) also match.
**No change to the numbers.**

The survey also avoids two mistakes in Abreu et al.'s own text (Section VI-B), which is worth keeping: their text
says VQC has the highest F1 among the quantum models on every dataset, but their Table IV shows QCNN higher on
CIC-IDS-17 and QSVM and QCNN higher on CICIoT2023; and it calls SVM (82.34) the best classical model on UNSW-NB15,
where CNN (86.72) is higher. The survey compares with CNN 86.72, which is right.

### 3b. Each value is the best of five IBM backends, which the survey does not say
**Where:** Table XXIX, Table XXV (QML-IDS row), Section VI-D.

**Problem:** Abreu et al. report every model on six backends (Tables II–III: the noise-free QASM simulator and five
IBM backends). Each value in their Table IV is the highest of the five IBM-backend values for that model and dataset,
so the backend changes from cell to cell (for example, CICIoT2023: VQC from Sherbrooke, QSVM from Brisbane, QCNN from
Kyoto). The classical baselines have one value each. Abreu et al. say this only in passing ("the best results
obtained in each model and backend combination", end of Section VI-A); Table IV does not name the backends.

**Fix:** add to the note under Table XXIX:
> Each quantum value is the highest F1 among the five IBM backends reported in [12] (Tables II–III), so different
> cells come from different backends; the classical baselines have a single value.

Checked cell by cell against Tables II–IV: all nine values are the per-cell maximum over the five IBM backends
(UNSW-NB15 QSVM 87.90 is a tie between Cairo and Osaka).

### 3c. How the IBM backends were run: the survey is more certain than the source
**Where:** Section VI-D opening paragraph and VI-D2 (p. 31), Table XXV (QML-IDS row), Table XXIX (backend column),
Table XXX (P2, "Real NISQ" = ×).

**Problem:** the survey says the QML-IDS results are Qiskit simulations with backend-derived noise and no documented
physical-QPU runs. Abreu et al. call the five IBM backends "real quantum computing environments", and also say these
environments incorporate the noise models, gates and topologies of actual quantum computers; in Section III they say
their proposal "is implemented using noisy backends". The paper does not say plainly whether jobs ran on the
devices or on their noise models.

**Fix:** keep the survey's reading but mark it as a reading. In VI-D2:
> Abreu et al. describe the five IBM backends as real quantum computing environments that incorporate each device's
> noise model, gates and topology; the paper does not state whether jobs ran on the physical devices or on noisy
> simulations of them.

In Table XXX, change "Real NISQ" for (P2) from × to "Unclear".

### 3d. "Four-qubit" is not in the source
**Where:** Section VI-D2 (p. 31), Table XXV ("4 qubits"), Section VIII-D (p. 42), Section XI-A (p. 46).

**Problem:** the text of [12] never states how many qubits or features the experiments used. Fig. 1 shows
four-qubit circuits (feature map and ansatz), but labels them as examples.

**Fix:** "four-qubit example circuits (Fig. 1 of [12]); the qubit count of the experiments is not stated". **[check]**
the ISCC version (IEEE Xplore) in case it adds the count.

### 3e. "Highest reported binary result" is 95.88, not 95.60
**Where:** Section VI-D2 (p. 31) and Section XI-A (p. 46).

**Problem:** 95.60 (QCNN, CIC-IDS-2017) is the highest value in Abreu et al.'s Table IV. Their Table II reports 95.88
for the same model on the noise-free QASM simulator.

**Fix:** "Its highest binary result on the IBM backends (its Table IV) is 95.60% for QCNN on CICIDS2017 (95.88% on the
noise-free simulator)."

### 3f. Fig. 1 gives a QML-IDS range that leaves out CICIoT2023
**Where:** Fig. 1 (p. 2), "Reported range" row, QML-IDS column: 86–96% F1.

**Problem:** QML-IDS reports 78.92–82.56% F1 on CICIoT2023 (Table XXIX), below the range shown.

**Fix:** "79–96% F1 (dataset-dependent)", or keep 86–96% and add "UNSW-NB15 and CICIDS2017".

---

## 4. Smaller items found on the way (optional)

| # | Where | Problem | Fix |
|---|---|---|---|
| 4a | Table III caption | Says "in this project" | "in this survey" |
| 4b | Table III, "Quantum-inspired IDS" | Lists "quantum circuits" among the borrowed principles, then says no quantum circuits are applied | Use the Section III-D wording of Layer 4c: amplitude-amplification analogs, quantum-walk-inspired search, entanglement-inspired similarity; no quantum circuit is executed |
| 4c | Section VI-E3 (p. 32), QuantumNetSec [14] | QSVM on CICIoT2023 "from 76.15%"; 76.15 is also QML-IDS's VQC value on IBM Kyoto for CICIoT2023 | **[check]** against QuantumNetSec; may be correct, but the match is worth a look |

## 5. Still to do before the errata are final

- Look at the ISCC version for the qubit count (item 3d).
- Check QuantumNetSec's 76.15% (item 4c).
- Nouran decides which fixes go into the survey and which go into the thesis's related-work chapter only.
