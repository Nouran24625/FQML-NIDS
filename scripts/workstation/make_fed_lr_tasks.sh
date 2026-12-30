#!/usr/bin/env bash
# Writes the learning-rate test (docs/PREREG_LR.md, experiments/fed_final.py) as one command per line, for
# fed_grid.sbatch. Owner: Kareem. One task = one model, rate, fold and seed, with two arms: centralised and FedAvg on
# whole-family sites (vqc_lin and vqc_noent: FedAvg only). A task whose result files are finished is left out.
#
#   bash scripts/workstation/make_fed_lr_tasks.sh                      # 180 tasks, 270 runs
#   RATES=phase1 MODELS="mlp_p64 vqc" FOLDS=0 SEEDS=0 OUT=results/fed_lr_check.txt bash scripts/workstation/make_fed_lr_tasks.sh
#
# The run ID does not carry the learning rate and fed_final.py skips finished files, so every rate has its own folder
# (results/fed_lr/lr<rate>/). RATES=phase1 repeats the rate that the Phase 1 finals used for that model and fold,
# read from their committed summary: the check of PREREG_LR section 3.
set -euo pipefail

MODELS=${MODELS:-"mlp_p64 vqc vqc_lin vqc_noent"}   # question 1 first; the MLP trains in seconds, so a mistake shows early
RATES=${RATES:-"0.001 0.003 0.01"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-results/fed_lr_tasks.txt}
CACHE=${CACHE:-/var/tmp/$USER/e0_cache}    # node-local, as in make_fed_final_tasks.sh
PHASE1=results/fed_final/summary/summary_runs.csv

phase1_rate() {   # model, fold -> the learning rate of the Phase 1 finals (protocol A, whole-family sites, FedAvg)
  awk -F, -v m="$1" -v f="$2" '$1 == m && $2 == "A" && $3 == "sitesfam" && $4 == "fedavg" && $5 == f && !r { r = $8 }
                               END { if (r == "") exit 1; print r }' "$PHASE1"
}

[ -f fqml/data/preprocess.py ] || { echo "run this from the repository root" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")" results/fed_grid_logs     # sbatch needs the log folder
: > "$OUT"
for m in $MODELS; do
  arms="central,fedavg"
  case $m in vqc_lin|vqc_noent) arms="fedavg" ;; esac
for s in $SEEDS; do for f in $FOLDS; do for r in $RATES; do
  if [ "$r" = phase1 ]; then
    lr=$(phase1_rate "$m" "$f") || { echo "no Phase 1 rate for $m fold $f in $PHASE1" >&2; exit 1; }
    dir=results/fed_lr/phase1
  else
    lr=$r
    dir=results/fed_lr/lr$r
  fi
  id="$dir/runs/E0-ciciot2023-${m}-c8.top8"
  if [ -f "$id.sitesfam.fedavg-A-f$f-s$s.json" ] && { [ "$arms" = fedavg ] || [ -f "$id.iid.central-A-f$f-s$s.json" ]; }; then
    echo "skip (done): $m lr $r f$f s$s" >&2
  else
    echo "python -m experiments.fed_final --model $m --split sitesfam --protocol A --fold $f --seed $s --arms $arms --lr $lr --test-shots 0 --inputs data6 --threads 2 --out-dir $dir --cache-dir $CACHE" >> "$OUT"
  fi
done; done; done; done
n=$(wc -l < "$OUT")
echo "$n tasks in $OUT"
if [ "$n" -gt 0 ]; then
  echo "submit with:"
  echo "  FQML_REPO=$PWD sbatch --nice=1000 --array=0-$((n - 1))%2 --export=ALL,TASKS=$OUT scripts/workstation/fed_grid.sbatch"
fi
