# Q-1b — Shot noise against DP noise in the VQC's training gradient

**Author:** Nouran · **Reviewer:** Kareem · **Date:** 24 Nov 2026, re-measured on real rows 3 Dec 2026 · **Input to:** E5, D13, PRIV-4
**Data:** `results/spikes/Q1_shots_real_A_f0.json` (3 Dec: CICIoT2023 protocol A fold 0, 256 training rows, DATA-6 top 8,
real labels; batch 256, 128 and 1,024 shots; workstation CPU, Slurm job 702). Earlier synthetic run, kept for comparison:
`results/spikes/Q1_shots.json` (Q-1: Tesla T4, batch 64, synthetic inputs in [0, π], random labels).

## 1. The question
A VQC trained on hardware never sees an exact gradient: every `<Z>` comes from S measurements (shots), so the
gradient carries **shot noise**. DP-SGD adds **Gaussian noise** on purpose. If the two are of the same size,
DP noise on a quantum model partly "comes for free"; if shot noise is much smaller, it can be ignored when
reasoning about privacy-trained VQCs. This note puts both on one scale.

## 2. The two noises, per coordinate of the batch gradient
**DP-SGD (D13).** Each per-sample gradient g_i is clipped to norm C, the B clipped gradients are summed, and
Gaussian noise N(0, σ²C² I) is added before dividing by B. Per coordinate of the averaged gradient:

  Var_DP = σ² C² / B²

**Reported ε are RDP, not PRV.** This note works at fixed σ, not ε. Where an ε goes with a σ (D13 runs, PRIV-3, PRIV-4), the reported ε comes from
Opacus's RDP accountant: σ is calibrated so that RDP gives ε ≤ the target. RDP is the looser (larger) of the two
bounds; the PRV accountant's estimate is recorded beside it (`epsilon_prv`). In PRIV-3 check 1 on real rows,
RDP 7.995 / PRV 6.746 at a target of 8, and RDP 0.995 / PRV 0.680 at a target of 1. So the privacy actually
given is, if anything, stronger than the reported ε.

**Shots (Q-1).** With parameter shift, each derivative of `<Z>` is (`<Z>`(θ+π/2) − `<Z>`(θ−π/2)) / 2, both
terms estimated from S shots. The per-sample gradient error is unbiased with per-coordinate variance κ / S,
where κ depends on the model's readout and loss. Summed over B independent samples and averaged:

  Var_shot = κ / (B S)

(For one readout with |∂L/∂`<Z>`| ≤ 1, each derivative has variance ≤ (1/S + 1/S)/4 = 1/(2S), so κ ≤ 1/2: the
design-note bound.)

**They are equal at**

  **S\* = κ B / (σ² C²)**

Below S\* shots, shot noise is larger than DP noise; above it, DP noise dominates.

## 3. κ measured (real rows, 3 Dec)
κ = (measured per-sample shot-noise variance per coordinate) × S. It is the same at 128 and 1,024 shots, which
confirms the 1/S law. "κ used" is the mean of the two.

| Model | κ at 128 shots | κ at 1,024 shots | **κ used** | κ synthetic (24 Nov) | Gradient norm p50 / p90 / max (exact, per sample) | p50 synthetic |
|---|---|---|---|---|---|---|
| `vqc` (local readout, 64 params) | 1.305 | 1.310 | **1.31** | 1.31 | 1.23 / 1.66 / 2.08 | 1.34 |
| `vqc_lin` (linear readout, 120) | 0.747 | 0.749 | **0.75** | 0.75 | 1.28 / 1.68 / 2.10 | 1.47 |
| `vqc_noent` (no CNOTs, 120) | 0.756 | 0.751 | **0.75** | 0.66 | 3.27 / 3.46 / 3.73 | 3.10 |
| `vqc_binary` (50) | 0.500 | 0.497 | **0.50** | 0.50 | 0.52 / 0.58 / 0.69 | 0.56 |

On real rows κ is unchanged for `vqc`, `vqc_lin` and `vqc_binary` (within 0.01); for `vqc_noent` it rises from
0.66 to 0.75. The per-sample gradient norms move by at most 15% (median), and their spread is narrower than on
random labels (`vqc` p90 1.66 against 2.25).

The binary model sits exactly on the design bound (κ = 1/2). The 8-class `vqc` is above it, most likely
because its local readout multiplies each `<Z>` by an output weight starting at 2 and the loss gradient spreads
over eight correlated outputs; the bound assumed one output with |∂L/∂`<Z>`| ≤ 1. The measured κ, not the
bound, is what the tables below use.

## 4. Crossover S\* (no clipping: upper bounds)

**Batch 256 (D11 part 2):**

| Model | σ = 0.5, C = 1 | σ = 1, C = 1 | σ = 2, C = 1 | σ = 1, C = 0.1 |
|---|---|---|---|---|
| `vqc` | 1,339 | **335** | 84 | 33,477 |
| `vqc_lin` | 766 | **192** | 48 | 19,151 |
| `vqc_noent` | 771 | **193** | 48 | 19,287 |
| `vqc_binary` | 510 | **128** | 32 | 12,756 |

(Synthetic inputs, 24 Nov, σ = 1, C = 1: 335, 192, 169, 128. Only `vqc_noent` changes: 169 → 193.)

At batch 64 every value is 4× smaller (`vqc`, σ = 1, C = 1: 84 shots).

These are **upper bounds**: clipping shrinks a per-sample gradient, and its shot noise with it, whenever its
norm exceeds C. With C = 1 that is more than half of the samples of all three 8-class models (real-row median norms
1.23 `vqc`, 1.28 `vqc_lin`, 3.27 `vqc_noent`), so the true crossover is lower.

## 5. What it means
1. **At the D13 settings (B = 256, C = 1) and 1,024 shots, DP noise dominates.** Shot variance is 0.33 of the DP
   variance for `vqc` at σ = 1 (total noise standard deviation +15%), 0.19 for `vqc_lin` (+9%), 0.19 for
   `vqc_noent` (+9%), 0.13 for the binary model (+6%). Lower still after clipping.
2. **The clip norm decides.** S\* grows as 1/C²: at C = 0.1 shot noise dominates up to tens of thousands of
   shots. A privacy-trained VQC on hardware at a small clip norm would be limited by shots, not by DP.
3. **Shot noise is not a privacy mechanism here.** It is not calibrated to a sensitivity and no accountant covers
   it; it only adds to the noise the optimiser sees. It is never subtracted from the DP budget.
4. **Without DP, shot noise is the only noise.** At 1,024 shots the batch-gradient RMS error is 4.4% of the
   gradient for `vqc` on real rows at batch 256 (12% at 128 shots); the 21% of Q-1 was at batch 64 on random labels,
   whose batch gradient is small. Whether shot noise costs accuracy is what E5's shot-trained subset measures.

## 6. Limits
- Re-measured on real rows (3 Dec, after DATA-6 reached `main`):
  `python -m spikes.q1_shots --device cpu --batch 256 --repeats 3 --rows A_f0 --out results/spikes/Q1_shots_real_A_f0.json`
  (`--rows` draws 256 rows from the fold's training sample, at most 20,000 per attack type; DATA-6 top 8; real
  labels). One batch from protocol A fold 0 only; other folds have a different top 8 (DATA-6), not measured.
- κ and gradient norms are taken at the initial weights (seed 0); they may change during training.
- Step times in this run are from a workstation CPU and are not used here; the T4 times of Q-1 stand.
- Read-out noise and gate errors of real hardware add to shot noise; they are not modelled (no noisy simulation
  in Phase 1).
