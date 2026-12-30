# Running the federated grid on the university workstation (Kareem)

**Machine:** the CSIT compute pool, reached over the university VPN, so the data stays at the university. Jobs go
through **Slurm**. The limits that actually apply (student QOS, checked 24 Nov) are **16 CPU threads and 1 GPU
per user at a time, 2 days per job**. Docker isn't available; the project image runs under Singularity, through
the `fqml` wrapper in the account's `~/bin`. The wrapper also copies the cleaned datasets and the image to each
node's fast local disk on first use (the network file system reads at 15-35 MB/s).

**The wrapper** is `scripts/workstation/fqml`; the copy in use is `~/bin/fqml`. Install or update it with
`install -m 755 scripts/workstation/fqml ~/bin/fqml` (`install` writes it whole, so running jobs are not affected).
- It runs the code of `$FQML_REPO` at `/workspace` in the image. `FQML_REPO` has no default: without it `fqml`
  prints "set FQML_REPO to the clone you mean" and exits with status 1 (since 3 Dec; the old fallback to
  `~/FQML-NIDS` once ran an array in another member's checkout). Set it in each shell, e.g.
  `export FQML_REPO=$HOME/FQML-NIDS` for Kareem's grid, or put it before `sbatch`: Slurm passes the submitting
  shell's environment to the job, and `e0_grid.sbatch` / `fed_grid.sbatch` stop at once if it is missing.
- It stages and uses the dataset only when that clone holds `data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet`,
  because the parquet isn't in git. In a new clone, add it first with a hard link (no second 1.5 GB copy):
  `mkdir -p data/interim/ciciot2023_v1 && ln ~/FQML-NIDS/data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet data/interim/ciciot2023_v1/`
- The local copies are in `/local/$USER/fqml` on each node (about 2.4 GB of the 50 GB the account has there; job
  `/tmp` counts in the same 50 GB). Without a writable `/local/$USER` they go to `/var/tmp/$USER/fqml`. `/local` has no
  backup and deletes files not used for 21 days, so the wrapper keeps only copies there, never results, and checks at
  every start that each copy is still there with the right size. `FQML_NO_STAGE=1` turns copying off.
- It runs with `--cleanenv`, so no host variable reaches the code except the MLflow address and the four Slurm ids
  (`SLURM_JOB_ID`, `SLURM_ARRAY_JOB_ID`, `SLURM_ARRAY_TASK_ID`, `SLURMD_NODENAME`), which every result file records
  under `environment.slurm` (D14; passed on since 2 Dec, earlier files have `{}`).

## Run (from the repository root on the login node)

```bash
git pull                                              # the repository is publicly readable
bash scripts/workstation/make_fed_tasks.sh            # writes results/fed_tasks.txt, skips finished results
mkdir -p results/fed_grid_logs
FQML_REPO=$PWD sbatch --array=0-<N-1>%8 scripts/workstation/fed_grid.sbatch   # N = tasks; the script prints this line
squeue -u $USER                                       # progress; logs in results/fed_grid_logs/
```

Defaults: protocols A and B, 5 folds, 3 seeds:
- FED-2 attack grid: `mlp_p3000`.
- FED-6 zero-attacker control: `mlp`, `mlp_p3000`.
- FED-4 federated against local-only against centralised: `mlp_p3000,mlp`.

All of these at learning rate 0.01. Options are environment variables, for example:

```bash
PROTOCOLS="B" FOLDS="0 1" bash scripts/workstation/make_fed_tasks.sh
LR=0.003 MODELS_FED2="" MODELS_FED6="" MODELS_FED4="vqc" bash scripts/workstation/make_fed_tasks.sh   # VQC, tuned lr
```

- **`%8`** fills the 16-thread cap, since each task uses 2 threads. Use a lower number when someone else is
  running jobs on the same account.
- **Inputs:** DATA-6 (`fqml/data/preprocess.py`) is used as soon as it is in the checkout, and result files then
  get `_d6` in their names. Until then the stand-in top-8 is used, with `Number` and `IAT` excluded.
- **VQC learning rate:** the VQC must not run at the fixed 0.01. Protocol B showed it collapses
  (`results/FED_FIRST_PASS.md` 1b), so VQC jobs use the learning rate from D11 part 2's tuning.

Copy results back with `scp` (only the JSON files are small enough to bother; the laptop link runs at about
2 MB/s).

## E0 (Nouran)

Same machine and `fqml` wrapper. E0 runs depend on each other, so the list is made in stages: run the script,
submit what it prints, and run it again when that batch has finished. Each call lists only the runs that are ready.

```bash
git pull
bash scripts/workstation/make_e0_tasks.sh       # writes results/e0_warmup.txt, e0_tasks.txt, e0_tasks_big.txt
mkdir -p results/e0_logs
# then the sbatch lines it prints, in this order:
#   1. warm-up (--smoke runs that build the twin and input caches; %1 the very first time)
#   2. results/e0_tasks.txt at %8 (2 CPUs, 8 GB each)
#   3. results/e0_tasks_big.txt (XGBoost and Random Forest at N = 50,000: 4 CPUs, 48 GB, %2)
```

Order of the stages: seed 0 of protocol A on every fold (tunes it) → seeds 1 and 2 of A and the side checks
(depth 2 and 4, N = 20,000, shot-trained `vqc` and `vqc_lin`) → protocol B, seeds 0–2. 765 runs in all
(PREREG_E0 §6, D11 part 2). Options: `FOLDS="0"`, `SEEDS="0"`, `PROTOCOLS="A"`, `SETS="core ladder reference side"`.

- **Inputs:** with DATA-6 in the checkout the runs go to `results/e0/`; without it, to `results/e0_standin/`
  (first-pass and pipeline check only, never reported, never reused for DATA-6 runs).
- **First pass now:** `FOLDS="0" bash scripts/workstation/make_e0_tasks.sh` on the stand-in shows crashes, run
  times and memory per model, and whether a chosen learning rate sits at the edge of its search space (D11 part 2
  "revisit if").

## Older runner

`run_fed_grid.sh` runs the same experiments with `xargs` on a machine with Docker and no scheduler (the plan
before the workstation was set up). It still works there; on the workstation use the Slurm path above.

## Final runs, scored like E0 (FED-1 / FED-4 finals)
The grid above scores on the validation block, with thresholds set on the rows they are applied to. The final runs
use `experiments/fed_final.py` (arms: FedAvg, local-only, centralised, and centralised with FedAvg's fresh-Adam-per-round
schedule, `central_reset`; `results/FED_FIRST_PASS.md` §0d): EXP-0's rows, inputs and class weights, thresholds from the validation block, the
test block scored once with EVAL-1 (no-twin rows, per type, unseen types), 1,024-shot scores for the VQC, and E0
result files (`results/fed_final[_standin]/runs/`).

```bash
bash scripts/workstation/make_fed_final_tasks.sh       # writes results/fed_final_tasks.txt
FQML_REPO=$PWD sbatch --array=0-<N-1>%8 --export=ALL,TASKS=results/fed_final_tasks.txt scripts/workstation/fed_grid.sbatch
python -m fqml.exp.results --dirs results/fed_final_standin --out results/results_log_fed_standin.csv
```

Default: `vqc` against `mlp_p64` on IID, sites and whole-family sites, protocols A and B, 5 folds, 3 seeds. Until
DATA-6 is on `main` the inputs are EXP-0's stand-in and the files go to `results/fed_final_standin/`. The learning
rate comes from EXP-0's tuning file for the same model and fold once Nouran's tuning runs exist (D11 part 2), a fixed
value before that (recorded as `lr_from`). The first run of a node hashes every row once for the twin test
(`data/interim/e0_cache/`, about 375 MB).

## Learning-rate and entanglement test
Rules: `docs/PREREG_LR.md`. The same runner as the final runs, with one results folder per learning rate
(`results/fed_lr/lr<rate>/`). First the check against Phase 1 (section 3 of the rules), then the 180 tasks (270 runs):

```bash
RATES=phase1 MODELS="mlp_p64 vqc" FOLDS=0 SEEDS=0 OUT=results/fed_lr_check.txt bash scripts/workstation/make_fed_lr_tasks.sh
bash scripts/workstation/make_fed_lr_tasks.sh          # writes results/fed_lr_tasks.txt and prints the sbatch line
```

The printed line runs two tasks at a time (4 threads). Running the script again lists only the unfinished tasks.
