# E0 runner: `--exclude noTotRate` (protocol B sensitivity check)

**For:** PREREG_E0 §7, row of 3 Dec 2026 (proposed). The check runs only once all four approve that row.
**Files touched:** `fqml/exp/e0.py` (runner), `fqml/data/preprocess.py` (one small option), `scripts/workstation/make_e0_tasks.sh`, `fqml/eval/e0_tables.py`, `tests/test_e0_runner.py`.
**Size:** about 60–80 lines of code plus tests; about an hour. Nothing here changes a main E0 run, its run ID or its result file.

## 1. What it does

The six core models (`vqc`, `vqc_lin`, `vqc_noent`, `mlp_p64`, `mlp_p120`, `rff`) are run under protocol B, on 5 folds × 3 seeds = 90 runs. The top 8 is re-chosen by DATA-6 on each fold's training rows with `Tot sum` and `Rate` removed as well as `IAT` and `Number` (33 features remain). Everything else is identical to the main protocol B runs: N = 5,000, the protocol A majority setting with no new tuning, the same metrics and the same twins.

## 2. Command line

```
python -m fqml.exp.e0 --model vqc --protocol B --fold 0 --seed 0 --exclude noTotRate
```

- `--exclude` takes a **named set**, not a free list. The runner holds the only allowed sets:
  ```python
  EXCLUDE_SETS = {"noTotRate": ("Tot sum", "Rate")}   # PREREG_E0 §7, 3 Dec 2026
  ```
  A free list would let a typo (`Totsum`, `rate`) create a new, unregistered variant without anyone noticing. Any other value stops the run with "unknown exclude set; allowed: noTotRate".
- The default is no extra set, which gives the main runs, unchanged.

## 3. `Setting` (e0.py)

- New field `extra_exclude: str = ""`, the set name or empty. It goes **last** in the dataclass, so every existing positional call (`Setting(model, features, protocol, …)`, including in `base`) keeps working.
- `__post_init__` checks:
  - the name is `""` or a key of `EXCLUDE_SETS`
  - if set: `protocol == "B"`, `features == "top8"`, the model is one of the six core models, `rows_per_type == 5000`, and it is not a side check (`layers == 3`, `train_shots == 0`). These are the limits the PREREG row registers; anything else stops with a clear message.
- New property `exclude` returns `EXCLUDE + EXCLUDE_SETS[extra_exclude]` (or just `EXCLUDE`).
- `variant` appends `.{extra_exclude}` **last**: `c8.top8.noTotRate`, which matches the PREREG row. Run ID: `E0-ciciot2023-vqc-c8.top8.noTotRate-B-f0-s0`.
- **Tuning reuse.** `majority_choice()` builds its file names from `setting.key("A")`. With the new variant those files don't exist, so the run would stop. Fix: in `plan_settings`, for protocol B call `majority_choice(out_dir, setting.without_exclude)`. Here `without_exclude` is a new property returning the same setting with `extra_exclude=""`. The result's `plan["files"]` then lists the main protocol A tuning files, which is the record that no new tuning happened. Do **not** change `base` (side checks use it).

## 4. Inputs

**Settings files.** These must not overwrite the main ones. The main file is `results/preprocess/ciciot2023_B_f{k}.json`; the new files are `results/preprocess/ciciot2023_B_f{k}.noTotRate.json`.

- `fqml/data/preprocess.py` (Ganna's module; a two-line change, so tell her):
  - `settings_path(dataset, protocol, fold, out_dir, suffix="")` returns `…_f{fold}{suffix}.json`
  - a `--suffix` option on the command line
  - fit command:
    ```
    python -m fqml.data.preprocess --protocol B --exclude "IAT,Number,Tot sum,Rate" --suffix .noTotRate
    ```
  - The refits take seconds per fold.
- `load_inputs(…)`:
  - gets the setting's exclude tuple and suffix
  - reads `…_f{fold}{suffix}.json`
  - replaces the hard-coded check `set(exclude) != set(EXCLUDE)` with a check against **the setting's** exclude, so a file fitted with the wrong list stops the run (this is the guard against the free-text `--exclude` of preprocess.py)
  - the "missing" message prints the fit command above, including `--exclude` and `--suffix`
  - the stand-in path refuses `extra_exclude` (stand-in results are never reported)
- `Data6.__init__`: `self.features` filters on the setting's exclude, not the module constant. This matters only for `features == "all"`, which the guard in §3 already forbids, but it keeps the record honest.

**Twins stay as they are.** A twin is a test row identical to a training row on the 35 input features. That is a property of the rows, not of the model's inputs, and keeping it means the "without twins" numbers compare like for like with main protocol B. The twin cache file name does not include the exclude, which is correct.

**Result file:** `inputs.exclude` writes `list(setting.exclude)` (4 names), `setting.extra_exclude` is added, and `inputs.names` already records the re-chosen top 8.

## 5. Task list (`make_e0_tasks.sh`)

- New set `sens` in `SETS`, **not in the default list**, so it only runs when asked: `SETS="sens" bash scripts/workstation/make_e0_tasks.sh`.
- It lists the 90 runs only when:
  - all five protocol A tuning files exist for that model (same rule as main protocol B), and
  - `results/preprocess/ciciot2023_B_f{k}.noTotRate.json` exists for the fold. Otherwise it skips the fold and prints the fit command, as it already does for the main files.
- Memory and CPUs are the same as the main protocol B runs of each model, in `e0_tasks.txt`.

## 6. Table (`e0_tables.py`)

- Main tables need no change: they filter `variant == MAIN`, and `t_side_checks` is protocol A only, so the new variant cannot leak into either.
- New `t_sensitivity_B(log)`: one row per core model, from protocol B runs:
  - main vs `noTotRate`, mean over folds of the per-fold seed means:
    - unseen types detected at 1% FPR
    - unseen types detected at 0.1% FPR
    - 8-class macro-F1
  - the difference (`noTotRate − main`)
  - the number of folds where both exist
  - Label: "B, top 8 without Tot sum/Rate (sensitivity check; does not create or remove a win, §1)".
  - No t-test in this table: the PREREG row registers it as a report beside the results, not as a new comparison.
- **Also print each fold's re-chosen top 8.** If its place is taken by a near-copy (e.g. `Tot size` or `AVG` stepping in for `Tot sum`), the reader must see that; otherwise the check could look like a pass when the shortcut simply came back under another name.

## 7. Tests (`tests/test_e0_runner.py`)

1. `Setting("vqc", protocol="B", extra_exclude="noTotRate").variant == "c8.top8.noTotRate"`, and its run ID matches INTERFACES §5.
2. `Setting(...)` with `extra_exclude="noTotRate"` raises for: protocol A; `features="all"`; model `rf`; `rows_per_type=50000`; `layers=2`; and the name `"Totsum"`.
3. A main setting's variant and run ID are **unchanged** (regression test: existing result files must still be found as done).
4. `plan_settings` for the new variant reads the main protocol A tuning files (use a temporary out_dir containing five fake tuning files).
5. `load_inputs` stops when the `.noTotRate` settings file has a different exclude list.
6. A `--smoke` run with `--exclude noTotRate` on fold 0 finishes and writes `inputs.exclude` with 4 names and a top 8 without `Tot sum` or `Rate`.

## 8. Order on the workstation

1. All four approve the PREREG §7 row. Until then the code can be merged, but the runs don't start.
2. Merge the PR (the code is safe to merge early: off by default).
3. Fit the five `.noTotRate` settings files (seconds each) and commit them, like the main ones.
4. Run the smoke test (test 6) on the workstation.
5. `SETS="sens"` → 90 runs, about 50 h of run time (up to about 65 h), about 7–9 h at 8 runs at a time (PREREG estimate). Queue them **after** the main protocol B runs, so they never delay them.

## 9. Not in scope

- No new tuning, no new models, no protocol A or C version.
- No change to the 35-feature twin definition.
- Not used for Kareem's federated grid (`experiments/fed6_zero_attacker.py` has its own `--exclude` and file tags).
