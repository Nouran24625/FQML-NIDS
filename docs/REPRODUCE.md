# Reproducing the results

How to get every result table of the project again from a fresh clone, on a laptop with Docker. Owner: Kareem.
First version, 29 Dec 2026. A second member follows it on another laptop before Gate 2 (planned 16 Jan, Ganna).

There are three levels. Level 1 is enough to check that the tables in the thesis come from the results in this
repository.

| Level | What it shows | Needs |
|---|---|---|
| 1. Rebuild the tables | the tables in git come from the result files in git, by script | Git, Docker |
| 2. Repeat one run | the code and the data give a stored result again | level 1 and the cleaned dataset (1.5 GB) |
| 3. Repeat a whole grid | all of it | the workstation, several days |

Commands are the same in PowerShell and bash. Run them from the repository folder.

## 0. Set up

```bash
git clone https://github.com/Nouran24625/FQML-NIDS.git
cd FQML-NIDS
docker compose -f docker/compose.yml up -d --build dev
docker compose -f docker/compose.yml exec dev python -m pytest -q
```

The first build downloads and compiles for a while. The library versions are fixed in `requirements/lock.txt` and
`requirements/torch-version.txt` (D5). The tests must end with no failures.

If another clone on the same laptop has its container running, this replaces that container, because both have the
name `fqml-nids`. No file is lost: run `up -d dev` in the other clone to go back.

## 1. Rebuild the tables

```bash
docker compose -f docker/compose.yml exec dev python scripts/rebuild_tables.py
```

This makes every table again in `runs/rebuild/` (git ignores that folder), compares it with the one in git and
prints SAME, DIFFERENT or MISSING for each. Nothing in `results/` changes. It takes less than a minute.

| Name for `--only` | Table in git | Made from (in git) | Made by |
|---|---|---|---|
| `e0` | `results/e0_tables*/E0_tables.md`, `t*.csv` | `results/results_log.csv` | `fqml/eval/e0_tables.py` |
| `federated` | `results/fed_final/summary/summary.md` | `summary_runs.csv` in the same folder | `experiments/fed_final_summary.py` |
| `privacy` | `results/priv4_preliminary/summary.md`, `summary.json` | the 220 files in `runs/` there | `experiments/priv4_summary.py` |
| `channel` | `results/e7/E7_tables.md`, `e7_cost.csv` | the files in `runs/` there | `experiments/e7_pq_federated.py` |

- The line with the date and the commit is not compared. Numbers may differ by 1 part in 10^9.
- Charts are made again but not compared, because another version of the drawing library stores the same chart in
  different bytes. Open the new and the old chart and look at both.
- All four must say SAME. `e0` is the slowest of them. Its tables are the final ones of 29 Dec 2026, made from
  `results/results_log.csv` (705 runs) and the settings files in `results/preprocess/`.
- **`federated` starts from one row per run and model**, not from the 480 result files, which are not in git. With
  those files, `python -m experiments.fed_final_summary results/fed_final` makes the CSV as well.
- `channel` holds the trial runs of E7 on synthetic rows until its real-message runs replace them.

The run log itself is made from the E0 result files (one JSON file per run, not in git, on the workstation):

```bash
docker compose -f docker/compose.yml exec dev python -m fqml.exp.results --dirs <folder> <folder> --out results/results_log.csv
```

Each `<folder>` holds a `runs/` folder. The script stops if the same run is in two of them.

## 2. Repeat one run

**The data.** Put the cleaned file at `data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet`. Members copy it from the
shared Drive. Anyone else downloads CICIoT2023 from its source and cleans it (`docs/DATASETS.md`,
`fqml/data/clean_ciciot2023_v1.py`). Then check the copy against the fingerprint in git:

```bash
docker compose -f docker/compose.yml exec dev python -m fqml.data.checksums verify interim/ciciot2023_v1
```

**A quick check** that the whole path works (a few hundred rows per type, its scores mean nothing).
The first time takes 2 to 3 minutes, because it prepares the dataset's twin index:

```bash
docker compose -f docker/compose.yml exec dev python -m fqml.exp.e0 --model mlp_p64 --protocol A --fold 0 --seed 0 --smoke
```

**The run.** The smallest model, first fold, first seed. It tries the 12 settings of `configs/tuning/`, keeps the best
on the validation block and scores the test block once. It takes about 8 minutes on a laptop (6 on the workstation):

```bash
docker compose -f docker/compose.yml exec dev python -m fqml.exp.e0 --model mlp_p64 --protocol A --fold 0 --seed 0 --threads 1 --out-dir runs/reproduce
docker compose -f docker/compose.yml exec dev python -m fqml.exp.results --dirs runs/reproduce --out runs/reproduce/log.csv
```

Compare `all_c8_macro_f1` in `runs/reproduce/log.csv` with the row of the same `run_id` in `results/results_log.csv`.

**What to expect.** This run should give 0.4118, the workstation's score, with learning rate 0.0009014. Other runs may not
give the same digits: the reported runs were made on the workstation, and the same run and seed can differ by up to 0.06
macro-F1 between a laptop and the workstation (D14). A larger difference means that something is wrong: check the data
fingerprint and the commit first. For this reason a laptop run never enters a reported table.

The result file of a laptop run can say `"dirty": null` under `environment.git`: Git did not answer inside the container, so
the run doesn't know whether the code was changed. Check it with `git status` on the laptop.

## 3. Repeat a whole grid

On the workstation, through Slurm, from a clean clone at a reviewed commit (D14). `scripts/workstation/README.md` has
the setup and the rules of the shared account. Each script writes a list of the runs that are not finished yet and
prints the command that submits it.

| Result | Runs | Script in `scripts/workstation/` |
|---|---|---|
| E0, protocols A and B | 435 and 90 | `make_e0_tasks.sh`, again after each batch, because later runs use the tuning of earlier ones |
| E0, sensitivity check of protocol B | 90 | `SETS="sens" bash scripts/workstation/make_e0_tasks.sh` |
| E0, protocol C | 90 | no list script: `python -m fqml.exp.e0 --protocol C ...` per model, fold and seed, after protocol A |
| Federated finals | 180 tasks, 480 result files | `make_fed_final_tasks.sh` |
| Privacy pilot | 220 | `make_priv4_tasks.sh` |

## 4. Not in this guide yet

- The attack and defence runs on the final inputs and the learning-rate test. Their tables join
  `scripts/rebuild_tables.py` in the pull requests that add their results.
- The runs on real quantum hardware. They can't be repeated exactly: the machine's error rates change every day.

## 5. Record of tests

| Date | Who | Where | Levels | Outcome |
|---|---|---|---|---|
| 29 Dec 2026 | Kareem | Windows laptop, Docker, 8 CPUs | 1, 2 | Level 1: all four tables SAME. Level 2: macro-F1 0.41177987, the same digits as the workstation (449 s). The image was built before the test. |
