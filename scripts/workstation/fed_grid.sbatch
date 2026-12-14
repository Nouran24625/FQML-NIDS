#!/bin/bash
# One task of the federated grid per array index: line (index + 1) of $TASKS (default results/fed_tasks.txt).
# Owner: Kareem. Make the list first (make_fed_tasks.sh, or make_fed_final_tasks.sh with
# --export=ALL,TASKS=results/fed_final_tasks.txt), then, from the repository root:
#   mkdir -p results/fed_grid_logs
#   FQML_REPO=$PWD sbatch --array=0-<tasks - 1>%8 scripts/workstation/fed_grid.sbatch
# Each task is small and runs on 2 threads; the student QOS allows 16 threads per user, so %8 fills it. Use a
# lower % when someone else runs on the same account. `fqml` runs the command inside the project image
# (Singularity copy of docker/compose.yml "dev").
#SBATCH --job-name=fedgrid
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=results/fed_grid_logs/%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKS:-results/fed_tasks.txt}")
echo "[$(hostname)] task $SLURM_ARRAY_TASK_ID: $cmd"
# FQML_REPO comes from the submitting shell (sbatch passes the environment on); fqml refuses to run without it.
: "${FQML_REPO:?set FQML_REPO to the clone you mean}"
echo "[$(hostname)] code: $FQML_REPO"
# shellcheck disable=SC2086
"$HOME/bin/fqml" $cmd
