# Gate 1: E0 and the privacy groundwork (Nouran)

**For:** Gate 1 dry run, Thu 17 Dec 2026, and Gate 1, Fri 18 Dec 2026 · **Owner:** Nouran · **Written:** 4 Dec 2026

**What Gate 1 asks of this part:** the E0 report (protocols A and B, 5 folds × 3 seeds, judged by the
pre-registered rules) and DP-SGD checked against Opacus and running on real data. Every number below is marked
with its status. Final E0 numbers come from the E0 report on 18 Dec; **none is quoted here before then.**

## 1. Talking points (4 minutes)

1. **The question.** On CICIoT2023, tested without leakage, does a small quantum circuit (VQC) detect attacks
   better than classical models of the same size, and how far is it from the best classical models? The rules
   that decide the answer were written down on 24 Nov, before any tuning (`docs/PREREG_E0.md`).
2. **Why "without leakage" is the contribution.** We found three ways CICIoT2023 inflates scores, and removed
   each before E0 ran:
   - a random split puts copies of test rows into training (Checkpoint 1: 0.628 vs 0.575 8-class macro-F1);
   - `Number`, the packet-window size of the recording, acted as a shortcut: without it, unseen attack types
     caught at 1% false alarms fell from 98.0% to 51.9% (24 Nov check);
   - binary F1 near 1 hid that a third to a half of benign traffic raised alarms, so we judge detection at fixed
     false-alarm rates instead.
3. **A fair rival for the circuit.** The VQC (64 parameters) is compared with an MLP of the same size, with RFF
   (a classical model built from the same frequencies the circuit can express), and with itself without
   entanglement. Every model gets the same data, 12 tuning settings per model and 5 folds × 3 seeds; a fixed
   statistical test decides.
4. **What ran.** Per-fold preprocessing (DATA-6) is merged and tested; the full protocol A grid (435 runs) ran
   on the university cluster from one code version; {{protocol B status}}. {{fill on 18 Dec: outcome
   sentence from the E0 report}}.
5. **Privacy is ready for the next phase.** Our DP-SGD matches Opacus on privacy accounting, noise and clipping,
   and a canary audit finds no leak beyond the promised ε. The privacy pilot (PRIV-4) measures how much
   detection each model loses at ε = 8, 4, 1.
6. **If the VQC does not win,** that is a pre-registered result, not a failure: the stop rule says we report it
   and do not re-tune the circuit to change it. The later phases (federation, attacks, privacy) do not depend
   on a quantum win.

## 2. Status of each item (as of 4 Dec; update on 17 Dec)

| Item | Status | Where |
|---|---|---|
| EXP-1: E0 pre-registration | final 24 Nov; §7 changes listed with dates | `docs/PREREG_E0.md` |
| DATA-6: per-fold preprocessing | merged; built from the spec, reviewed by Ganna | #65 |
| CLS-2 / Q-4: tuning (fold 0, seed 0) | done on DATA-6 inputs | `results/e0/tuning/` on the workstation (not in the repo) |
| E0 protocol A grid | running, ends about 6–7 Dec (power cut 4 Dec may delay it) | `~/FQML-NIDS-grid` |
| E0 protocol B + sensitivity check | after protocol A; sensitivity check needs all four approvals | PREREG_E0 §7 |
| Protocol C (CICIoMT2024) | data downloaded and matched (D16, #70); cleaner DATA-8b next; cut-off 11 Dec | #70, PREREG_E0 §7 |
| Q-1 / Q-1b: shot noise | done, re-measured on real rows | `docs/notes/Q1b_shot_noise_vs_dp.md`, #68 |
| PRIV-2 / PRIV-3: DP-SGD and its checks | done on real data; check 1 reported as pre-specified | #68 |
| PRIV-4: privacy pilot (220 runs) | running; plan committed before any run | #69 |
| E0 report | method sections drafted; numbers after the grid | #73 |

## 3. Evidence so far, with its status

- **Shortcut check for `Tot sum` and `Rate` (decision check, fold 0, validation, not an E0 result).** The rule
  for dropping a feature was written before the check (D9, 3 Dec). Neither feature meets it, so both are kept.
  But with the top 8, unseen-type detection under protocol B fell 0.974 → 0.787 → 0.492 as they were removed, so
  E0 adds a protocol B sensitivity check without them and names it as a limitation.
- **DP-SGD against Opacus (PRIV-3, real fold-0 rows).** Privacy accounting matches (ε 7.995 vs 7.999 at target
  8; noise multiplier 0.538 in both). Check 1 (validation F1 within 0.05) passed at ε = 1 and **failed at ε = 8
  by 0.002 on the pre-specified single seed**, and is reported as failed. The follow-up over 25 seeds gave a mean
  gap of +0.003 (95% interval −0.014 to +0.020); sampling, clipping and per-sample gradients are identical. So the
  single-seed check was noise, and our implementation is used for every PRIV-4 model.
- **Canary audit.** Without privacy it detects leakage (184 of 200 guesses right); at ε = 8 and ε = 1 the leak it
  measures stays far below the promised ε. The audit works and DP-SGD passes it.
- **Shot noise vs privacy noise (Q-1b, real rows).** At 1,024 shots, DP noise still dominates: shots add at most
  about 15% to the noise for `vqc` and about 9% for the other circuits.

## 4. Questions we expect, with short answers

- **"Why is a 59-parameter MLP a fair rival for a 64-parameter circuit?"** It is the closest an 8-input,
  8-output network gets; the size ladder (59 to 3,000 parameters) also gives the circuit's classical-equivalent
  size, so the comparison does not rest on one network.
- **"Why compare with RFF?"** A VQC's output is a sum of sines and cosines of its inputs. RFF uses the same kind
  of features classically; if the circuit cannot beat it, the quantum part adds nothing beyond its feature map.
- **"Couldn't a better-tuned VQC win?"** Every model gets 12 pre-committed tuning settings of its own, and the stop rule
  forbids re-tuning the VQC after the result. Two tunings of the same classical network give us the size of
  tuning noise, and differences below it are not claimed.
- **"Why only 5,000 rows per attack type?"** The same N keeps every compared model on the same data. Whether the
  ranking depends on N is tested at N = 20,000.
- **"Why drop `Number` but keep `Tot sum`?"** `Number` is a recording setting, and removing it changed only
  unseen-type detection (a shortcut's fingerprint). `Tot sum` also carries real traffic information: removing it
  costs protocol A 0.070–0.078 macro-F1 (0.10 with `Rate` removed too). The rule was written before the check, and its effect is reported.
- **"Why simulation, not a quantum computer?"** Phase 1 asks whether the model helps at all; exact simulation
  removes hardware noise from that question. Shot scores show the effect of finite measurements; hardware comes
  later.
- **"What does the privacy guarantee cover?"** One row (example-level ε), δ = 10⁻⁶; not a device or a whole
  site. The reported ε comes from the RDP accountant, the looser bound, with PRV beside it.
- **"How do you know the results aren't one lucky run?"** Seeds of the same model can differ by several points,
  so only means over 5 folds × 3 seeds, with corrected intervals, are results.

## 5. Waiting on

- The workstation (offline since 4 Dec, ~12:30) and the account extension past 8 Dec.
- Protocol B sensitivity check: approval of all four, and the runner's `--exclude` option.
- Protocol C: DATA-8b (Ganna) and DATA-9 by 11 Dec.
