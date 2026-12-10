#!/bin/bash
# One E0 run per array index: line (index + 1) of $TASKS (default results/e0_tasks.txt). Owner: Nouran.
# Make the lists first (scripts/workstation/make_e0_tasks.sh prints the exact sbatch lines), then, from the
# repository root:
#   mkdir -p results/e0_logs
#   FQML_REPO=$PWD sbatch --array=0-<tasks - 1>%8 scripts/workstation/e0_grid.sbatch
#   FQML_REPO=$PWD TASKS=results/e0_tasks_big.txt sbatch --cpus-per-task=4 --mem=48G --array=0-<n - 1>%2 scripts/workstation/e0_grid.sbatch
# The student QOS allows 16 threads per user: %8 at 2 CPUs fills it. Lower the % when others use the account.
# A seed-0 protocol A run trains 12 trials, so it is the longest kind (hours on 1 thread for the VQCs).
#SBATCH --job-name=e0
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=results/e0_logs/%A_%a.log
set -euo pipefail
TASKS=${TASKS:-results/e0_tasks.txt}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} PYTHONUNBUFFERED=1
cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
[ -n "$cmd" ] || { echo "no line $((SLURM_ARRAY_TASK_ID + 1)) in $TASKS"; exit 1; }
echo "[$(hostname)] $TASKS task $SLURM_ARRAY_TASK_ID: $cmd"
# FQML_REPO comes from the submitting shell (sbatch passes the environment on); fqml refuses to run without it.
: "${FQML_REPO:?set FQML_REPO to the clone you mean}"
echo "[$(hostname)] code: $FQML_REPO"
# shellcheck disable=SC2086
"$HOME/bin/fqml" $cmd
