#!/usr/bin/env bash
# Writes the FED-1 / FED-4 final grid (experiments/fed_final.py) as one command per line, for fed_grid.sbatch.
# Owner: Kareem. A task whose four result files (fedavg, local, central, central_reset) are all finished is left
# out; a task with some of them finished trains and scores only the missing arms.
#
#   bash scripts/workstation/make_fed_final_tasks.sh
#   MODELS="vqc" SPLITS="sites" PROTOCOLS="A" FOLDS="0" SEEDS="0" bash scripts/workstation/make_fed_final_tasks.sh
#   FQML_REPO=$PWD sbatch --array=0-<tasks - 1>%8 --export=ALL,TASKS=results/fed_final_tasks.txt scripts/workstation/fed_grid.sbatch
#
# Default: the matched pair of PREREG_E0 (vqc, 64 parameters, against mlp_p64) on IID, sites and whole-family
# sites, protocols A and B, 5 folds, 3 seeds. Inputs are DATA-6 when fqml/data/preprocess.py is in the checkout
# (results/fed_final/), the EXP-0 stand-in otherwise (results/fed_final_standin/).
set -euo pipefail

MODELS=${MODELS:-"mlp_p64 vqc"}
SPLITS=${SPLITS:-"iid sites sitesfam"}
PROTOCOLS=${PROTOCOLS:-"A B"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-results/fed_final_tasks.txt}
CACHE=${CACHE:-/var/tmp/$USER/e0_cache}   # node-local (Singularity binds /var/tmp); /pool reads at ~14 MB/s

dir=$([ -f fqml/data/preprocess.py ] && echo "results/fed_final" || echo "results/fed_final_standin")
: > "$OUT"
for p in $PROTOCOLS; do
  for f in $FOLDS; do
    for s in $SEEDS; do
      for m in $MODELS; do
        for sp in $SPLITS; do
          v="c8.top8.${sp//./}"
          id="E0-ciciot2023-${m}-${v}"
          pooled="E0-ciciot2023-${m}-c8.top8.iid"      # central and central_reset: one file per fold and seed
          if [ -f "$dir/runs/${id}.fedavg-${p}-f${f}-s${s}.json" ] && [ -f "$dir/runs/${pooled}.central-${p}-f${f}-s${s}.json" ] \
             && [ -f "$dir/runs/${pooled}.central_reset-${p}-f${f}-s${s}.json" ] \
             && [ -f "$dir/runs_local/${id}.local-${p}-f${f}-s${s}.json" ]; then
            echo "skip (done): $m $sp $p f$f s$s" >&2
          else
            echo "python -m experiments.fed_final --model $m --split $sp --protocol $p --fold $f --seed $s --threads 2 --cache-dir $CACHE" >> "$OUT"
          fi
        done
      done
    done
  done
done
echo "$(wc -l < "$OUT") tasks in $OUT (results in $dir); submit with:"
echo "  FQML_REPO=$PWD sbatch --array=0-$(( $(wc -l < "$OUT") - 1 ))%8 --export=ALL,TASKS=$OUT scripts/workstation/fed_grid.sbatch"
