# Gate 1: the federated part (Kareem)

**For:** Gate 1 dry run, Thu 17 Dec 2026, and Gate 1, Fri 18 Dec 2026 · **Owner:** Kareem · **Written:** 4 Dec 2026

**What Gate 1 asks of this part** (`docs/SCOPE.md`): the federated pipeline is **made ready, not reported**. Gate 1 is
judged on E0 (Nouran's report). The federated work is shown as tools that are built and tested, plus first evidence
that tells E1 what to run. Every number below is marked with its status. **None is a reported result.**

## Update after Gate 1 (24 Dec 2026)

Sections 1–5 below are the notes as written for Gate 1 and keep the stand-in numbers. Since then, the federated finals
finished on DATA-6 (180 of 180 tasks, #108) and replace the FED-4 numbers in sections 1, 3 and 4. Source:
`results/FED_FIRST_PASS.md` §0e and `results/fed_final/summary/`.

**FED-4 on DATA-6, test block, protocol A, 5 folds × 3 seeds,** on attack types a site never held: right family /
detected at 1% false alarms, FedAvg against the site alone.

| Model | Sites, 8 attack types each | Whole-family sites |
|---|---|---|
| `mlp_p64` | family 0.53 vs 0.30; detected 0.60 vs 0.56 | family 0.39 vs 0.00; detected 0.56 vs 0.50 |
| `vqc` | family 0.56 vs 0.33; detected 0.50 vs 0.43 | family 0.32 vs 0.00; detected 0.28 vs 0.32 |

- **Holds:** FedAvg names never-held types better than the site alone in 15 of 15 runs for each model and split, and
  detecting them changes much less. There is no IID gap (within 0.03 macro-F1).
- **Holds:** the VQC under FedAvg is unstable on whole-family sites, at 0.44 ± 0.32 attack recall at 1% false alarms
  against 0.97 ± 0.01 for the MLP.
- **Changed:** on whole-family sites the VQC now names never-held types less often than the MLP (0.32 against 0.39,
  lower in 10 of 15 runs); the stand-in grid had 0.49 against 0.37. The inputs and the VQC's learning rate both
  changed, so the cause is not separated.
- **Attack and defence grid (FED-2, FED-6):** both MLPs are done on DATA-6 (24 Dec, internal until the Gate 1 sign-off;
  `results/FED_FIRST_PASS.md` §0f). The stand-in numbers below are superseded there; the VQC is still running.

**Status changes to section 2:** D12 is accepted (#81). For FED-8, the DATA-8b cleaner (#101) and the DATA-9 script
(#105) are merged; the FED-8 site manifest is built and goes to `main` in its own PR; DATA-9 has no agreed thresholds.

## 1. Talking points (3 minutes)

1. **What is built** (all on `main`, all tested):
   - Partitions: IID, sites holding 8 attack types each, and sites holding whole families (FED-3).
   - Training: a batched FedAvg loop that equals sequential training (largest difference 2e-10), with a local-only
     baseline (FED-7) and shared metrics (FED-1, EVAL-1).
   - Attacks and defences: label flipping, class suppression, coordinate-wise median and trimmed mean (FED-2, FED-6).
   - The final runner (`experiments/fed_final.py`, #57), which scores federated runs exactly like E0. It uses the
     same rows, inputs, validation thresholds and EVAL-1 test pass, and writes E0's result files.
   - The threat model (SEC-1) and the membership-inference plan, pre-registered (PRIV-5).
2. **The question federation answers here:** can a site detect attack types it never saw by learning from other
   sites? This is the minimum thesis's second item: FedAvg against local-only and centralised training on the sites
   split, scored on the attack types each site never held.
3. **First evidence** (stand-in inputs, 180 runs, test block, protocol A, *not reportable*): on types a site never
   held, FedAvg names the right family far more often than the site alone (sites split: MLP 0.50 against 0.30; VQC
   0.59 against 0.35; higher in 15 of 15 runs each). Detecting those types gains much less: +0.08 on the sites split;
   on whole-family sites +0.05 for the MLP and −0.06 for the VQC, which detects them *less* under FedAvg.
4. **Defences have a cost on realistic sites** (stand-in, validation block): robust aggregation stops a Web-hiding
   attack when sites look alike, but fails when each site holds different attack types. That is the setting federation
   is meant for.
5. **What it waits on:** the same runs on DATA-6 (now on `main`) start after E0's seed-0 tuning of each fold, because
   they take E0's learning rates. The two-lab run (FED-8) needs CICIoMT2024 cleaned (DATA-8b) and checked (DATA-9).

## 2. Status of each federated item

| Item | Status | Where |
|---|---|---|
| FED-1, FED-3, FED-7: metrics, partitions, local-only | done, tested | #25, #52, INTERFACES 2.2.0 |
| FED-2, FED-6: attacks, robust aggregators, zero-attacker control | done, tested; grid on 5 folds × 3 seeds (stand-in) | #24, #41, #53 |
| FED-4: federated vs local-only vs centralised | final runner done; stand-in grid done (180 runs) | #57, #64, #66 |
| FED-5 / D12: federated tree models | re-run on DATA-6 without `Number`, 30 runs; decision proposed | #75 |
| FED-8: two-lab dry run | waits for DATA-8b (Ganna; train/test split column and a manifest agreed) and DATA-9 | — |
| PRIV-5: membership-inference plan | pre-registered; runs after Gate 1 | `docs/PREREG_MIA.md` |
| SEC-1: threat model | done | `docs/THREAT_MODEL.md` |
| Chapter: attacks and defences | sections 1–6 and 8 drafted; 7 with Sheghaf after #61 | #49, #76 |
| Tests in this area | 97 pass on DATA-6 (#65's head, 903cc56); full suite on `main` 41f7175: 483 passed, 1 skipped (H-3, 4 Dec) | workstation login node, run interactively (no Slurm job ID); H-3 log `/pool/scratch/$USER/kareem-h3.log` |

## 3. First evidence, with its status

**FED-4, final runner, stand-in inputs, test block, protocol A, 5 folds × 3 seeds** (`results/FED_FIRST_PASS.md` §0d,
summary from #64). The scores are for attack types a site never held: right family / detected at 1% false alarms, FedAvg against
the site alone.

| Model | Sites, 8 attack types each | Whole-family sites |
|---|---|---|
| `mlp_p64` | family 0.50 vs 0.30; detected 0.62 vs 0.54 | family 0.37 vs 0.00; detected 0.55 vs 0.50 |
| `vqc` | family 0.59 vs 0.35; detected 0.45 vs 0.37 | family 0.49 vs 0.00; detected 0.24 vs 0.30 |

- **No cost of federation on IID sites:** centralised, centralised with FedAvg's optimizer reset, and FedAvg are
  within 0.025 macro-F1 for both models and both protocols. The 30 Nov "optimizer" finding (one run) is withdrawn (#66).
- **The VQC under FedAvg on whole-family sites is unstable,** at 0.36 ± 0.43 attack recall at 1% false alarms against
  0.98 for the MLP. It detects never-held types *less* than the site alone (9 of 15 runs lower).

**FED-2 / FED-6, attack grid, stand-in inputs, validation block** (chapter §3–4). Web recall under Web suppression,
FedAvg / median / trimmed mean, with 20% of sites malicious:

| Sites | No attack | Under attack |
|---|---|---|
| IID | 0.51 | 0.12 / 0.39 / 0.29 (both rules better in 15 of 15 runs) |
| 8 attack types each | 0.44 | 0.07 / 0.10 / 0.08 (no rule protects) |

With no attacker, median costs detection on whole-family sites (lower than FedAvg in 21 of 30 runs).

**FED-5 / D12, DATA-6 inputs, validation block, 30 runs** (#75). The per-client tree ensemble beats the mean site alone in
15 of 15 runs on every split of protocol A (+0.02 IID, +0.19 sites, +0.23 whole-family). It stays below pooled
XGBoost (−0.03, −0.10, −0.18), and on whole-family sites it loses DoS in 7–8 of 15 runs.

## 4. Questions to expect, with short answers

- **"Why isn't anything federated reported at Gate 1?"** The scope puts E0 first (`docs/SCOPE.md`, minimum thesis
  item 1). The federated runs need E0's tuned learning rates on DATA-6, so they come after E0's seed-0 tuning. The
  pipeline is ready, and the stand-in grid shows it runs end to end.
- **"Is the VQC better under federation?"** No quantum advantage is claimed. On the stand-in grid, it names
  never-held types as the same-size MLP does, detects less at fixed false-alarm rates, and is less stable on whole-family sites.
- **"How do you know the sites are realistic?"** They aren't real organisations. They are partitions of one campaign
  (chapter §8). The two-lab run with CICIoMT2024 (FED-8) is the first step towards different sites, and it waits for
  DATA-8b/DATA-9.
- **"Why trust these numbers?"** Every number is a mean over 15 runs (5 folds × 3 seeds), with spreads in the
  sources. One single-run finding
  was already withdrawn when the full grid disagreed. The same arm moves by up to 0.27 between seeds of one fold.
- **"Why do the robust rules fail?"** On sites with different attack types, an honest site that alone holds a family
  looks like an outlier, so the rule discards what only it knows (`docs/THREAT_MODEL.md` §3).
- **"What about privacy?"** DP-SGD is checked against Opacus and by a canary audit (PRIV-3, Nouran). The
  membership-inference study is pre-registered and runs after Gate 1. Every ε is example-level only (D13).

## 5. Before the dry run (Kareem)

- [ ] Re-check every number above against `main` on 16 Dec (#66, #75 and #76 merged on 4 Dec). If the DATA-6
      federated runs of fold 0 exist, add them as *preliminary, fold 0*.
- [ ] Make one slide from section 1 and the two tables in section 3, with the status marks kept on the slide.
- [ ] Ask Ganna for DATA-8b's status (FED-8) and Sheghaf for #61's (chapter §7), so the status table is current.
