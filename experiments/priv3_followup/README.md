# PRIV-3 check 1 follow-up (ε = 8), Owner: Nouran

These scripts produced the follow-up results reported beside the pre-specified PRIV-3 verdict. The verdict itself is
unchanged: check 1 is **False** at ε = 8 (F1 gap 0.052 > 0.05, job 701, `results/priv3/checks_A_f0.json`). The
follow-up does not re-score that check.

| Job (3 Dec) | Script | Writes |
|---|---|---|
| 704 | `eps8_gap.py`: seeds 0–4 at ε = 8, ours against Opacus, and the mechanics of one run (noise std, clipped norms, sample rate, steps, divisor, per-sample gradients on one batch) | `results/priv3/eps8_gap_A_f0.json` |
| 705 | `eps8_seeds.py`: the same comparison for seeds 5–24 | `results/priv3/eps8_gap_seeds5-24_A_f0.json` |
| 706 | `batch_sizes.py`: the Poisson batch sizes of one run each | `results/priv3/batch_sizes_eps8_A_f0.json` |

Run each one in the image from any directory, e.g. `FQML_REPO=$PWD ~/bin/fqml python -m experiments.priv3_followup.eps8_gap`.
They use the rows, inputs and Opacus run of `experiments/priv3_checks.py` (`load`, `opacus_run`, `macro_f1`).

**Changes from the code that ran.** The jobs ran these files as `fqml python - < <file>` from `~/logs/priv/`, with the
working directory at the repository root. Since then only two things have changed in each file:
- the docstring;
- the output path, which is now anchored to the repository root (`Path(__file__).resolve().parents[2]`) so the
  scripts work from any directory.

Every other line is identical.

**ε.** Reported ε are RDP, not PRV. All reported ε values come from Opacus's RDP accountant, for ours and for Opacus. That is the looser
(larger) of the two bounds, as D13 specifies. `dp_fit` also records the PRV accountant's estimate (`epsilon_prv`).
For example, check 1's run at target ε = 8 has RDP 7.995 and PRV 6.746.
