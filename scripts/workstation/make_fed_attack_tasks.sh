#!/usr/bin/env bash
# Writes the FED-2 / FED-6 final grid (experiments/fed_attacks_final.py) as one command per line, for
# fed_grid.sbatch. Owner: Kareem. One task = one model, split, protocol, fold and seed with all 4 attacks x 3
# aggregators; a task whose 12 result files are finished is left out.
#
#   bash scripts/workstation/make_fed_attack_tasks.sh
#   MODELS="vqc" PROTOCOLS="A" OUT=results/fed_attack_tasks_vqc.txt bash scripts/workstation/make_fed_attack_tasks.sh
set -euo pipefail

MODELS=${MODELS:-"mlp_p3000 mlp_p64"}
SPLITS=${SPLITS:-"iid dir0.5 sites sitesfam"}   # docs/ATTACKS.md section 6
PROTOCOLS=${PROTOCOLS:-"A B"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-results/fed_attack_tasks.txt}
CACHE=${CACHE:-/var/tmp/$USER/e0_cache}   # node-local, as in make_fed_final_tasks.sh

mkdir -p "$(dirname "$OUT")" results/fed_attacks/runs results/fed_grid_logs   # find and sbatch need them
: > "$OUT"
for m in $MODELS; do for p in $PROTOCOLS; do for s in $SEEDS; do for f in $FOLDS; do for sp in $SPLITS; do
  n=$(find results/fed_attacks/runs -name "E0-ciciot2023-${m}-c8.top8.${sp//./}.*-${p}-f${f}-s${s}.json" | wc -l)
  if [ "$n" -ge 12 ]; then
    echo "skip (done): $m $sp $p f$f s$s" >&2
  else
    echo "python -m experiments.fed_attacks_final --model $m --split $sp --protocol $p --fold $f --seed $s --threads 2 --cache-dir $CACHE" >> "$OUT"
  fi
done; done; done; done; done
n=$(wc -l < "$OUT")
echo "$n tasks in $OUT; submit with:"
echo "  FQML_REPO=$PWD sbatch --nice=1000 --array=0-$((n - 1))%3 --export=ALL,TASKS=$OUT scripts/workstation/fed_grid.sbatch"
