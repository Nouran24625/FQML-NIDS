#!/usr/bin/env bash
# Writes the PRIV-4 runs still to do, one command per line, VQC runs first (docs/notes/PRIV4_plan.md). Owner: Nouran.
#
#   bash scripts/workstation/make_priv4_tasks.sh          # writes results/priv4_tasks.txt and prints the sbatch line
#
# Finished runs (result file with "status": "preliminary" or "done") are left out, so re-running never repeats work.
# logreg runs are listed only once its tuning file exists (python -m experiments.priv4_pilot --tune-logreg).
# The array runs at most 8 at a time while the account is otherwise idle; scripts/workstation/priv4_throttle.sh
# drops it to 4 as soon as any other job of the account (the E0 grid first of all) is queued or running, and the
# array is submitted with a high nice value so pending E0 tasks start before it.
set -euo pipefail
cd "$(dirname "$0")/../.."
FOLD=${FOLD:-0}
SEEDS=${SEEDS:-"0 1 2 3 4"}
EPSILONS=${EPSILONS:-"inf 8 4 1"}
TUNING_DIR=${TUNING_DIR:-$HOME/FQML-NIDS-data6/results/e0_preliminary/tuning}
CACHE_DIR=${CACHE_DIR:-data/interim/e0_cache}
OUT=results/priv4_preliminary
TASKS=results/priv4_tasks.txt
VQCS="vqc vqc_noent"
CLASSICAL="rff logreg mlp_p64 mlp_p120 mlp_p128 mlp_p256 mlp_p512 mlp_p1000 mlp_p3000"

done_run() {   # $1 = run id
  local f="$OUT/runs/$1.json"
  [ -f "$f" ] && grep -q '"status": "\(preliminary\|done\)"' "$f"
}

: > "$TASKS"
n=0; skipped=0
for m in $VQCS $CLASSICAL; do
  if [ "$m" = logreg ] && [ ! -f "$OUT/tuning/PRIV4-ciciot2023-logreg-c8.top8-A-f$FOLD.json" ]; then
    echo "logreg: tuning file missing, run 'python -m experiments.priv4_pilot --tune-logreg' first; skipped" >&2
    continue
  fi
  if [ "$m" != logreg ] && [ ! -f "$TUNING_DIR/E0-ciciot2023-$m-c8.top8-A-f$FOLD.json" ]; then
    echo "$m: E0 tuning file missing in $TUNING_DIR; skipped" >&2
    continue
  fi
  for s in $SEEDS; do
    for e in $EPSILONS; do
      if done_run "PRIV4-ciciot2023-$m-c8.top8.eps$e-A-f$FOLD-s$s"; then skipped=$((skipped + 1)); continue; fi
      echo "python -m experiments.priv4_pilot --model $m --epsilon $e --seed $s --fold $FOLD --tuning-dir $TUNING_DIR --cache-dir $CACHE_DIR" >> "$TASKS"
      n=$((n + 1))
    done
  done
done
echo "wrote $n runs to $TASKS ($skipped already finished)"
if [ "$n" -gt 0 ]; then
  echo "mkdir -p results/priv4_logs"
  # FQML_REPO must name THIS checkout: ~/bin/fqml otherwise runs ~/FQML-NIDS (the shared federated checkout)
  echo "FQML_REPO=$PWD TASKS=$TASKS sbatch --job-name=priv4 --nice=10000 --output=results/priv4_logs/%A_%a.log --time=12:00:00 --array=0-$((n - 1))%8 scripts/workstation/e0_grid.sbatch"
  echo "nohup bash scripts/workstation/priv4_throttle.sh <array job id> > results/priv4_logs/throttle.log 2>&1 &"
fi
