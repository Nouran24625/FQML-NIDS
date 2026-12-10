#!/usr/bin/env bash
# Writes the E0 runs that are READY to run as one command per line, for e0_grid.sbatch. Owner: Nouran.
# Run list: docs/PREREG_E0.md section 6 and D11 part 2. Runner: python -m fqml.exp.e0 (EXP-0).
#
#   bash scripts/workstation/make_e0_tasks.sh                     # everything that is ready now
#   FOLDS="0" bash scripts/workstation/make_e0_tasks.sh           # first pass: fold 0 only
#   SETS="core" bash scripts/workstation/make_e0_tasks.sh       # only the six comparisons' models
#   SETS="sens" bash scripts/workstation/make_e0_tasks.sh       # protocol B sensitivity check (not in the default)
#
# Run it again after each batch finishes: E0 runs depend on each other, and only runs whose inputs exist are listed.
#   1. seed 0, protocol A: tunes the fold (12 trials) and writes <out>/tuning/<setting>-f<fold>.json
#   2. seeds 1 and 2, protocol A, and the side checks: need that fold's tuning file
#   3. protocol B, seeds 0-2: needs the tuning files of all five protocol A folds (majority setting)
# Finished runs (result file with "status": "done") are left out, so re-running never repeats work.
#
# Files written (paths relative to the repository root):
#   results/e0_warmup.txt   one --smoke run per fold and protocol whose caches are missing. Run these FIRST, with
#                           %1 the very first time (the first one hashes all 46.8 M rows once, ~375 MB of keys).
#   results/e0_tasks.txt    normal runs (2 CPUs, 8 GB)
#   results/e0_tasks_big.txt   XGBoost and Random Forest at N = 50,000 per type (more memory and threads)
#
# Inputs: DATA-6 when fqml/data/preprocess.py is in the checkout (results/e0/), otherwise the labelled stand-in
# (results/e0_standin/: a pipeline and first-pass check, never reported). The runner makes the same choice.
# With DATA-6, a fold whose settings file results/preprocess/<dataset>_<protocol>_f<fold>.json is missing is
# skipped (the runner would stop on it); fit it with python -m fqml.data.preprocess and run this script again.
# E0_OUTDIR=<dir> writes the results there instead (e.g. results/e0_preliminary before DATA-6 is on main).
#
# Set "sens" (PREREG_E0 section 7, 3 Dec 2026; only when asked, never in the default SETS): the six core models
# under protocol B, 5 folds x 3 seeds = 90 runs, with --exclude noTotRate (top 8 re-chosen without Tot sum and
# Rate). A run is listed when all five protocol A tuning files of its model exist (as for main protocol B) and
# results/preprocess/<dataset>_B_f<fold>.noTotRate.json exists; otherwise the fold is skipped and the fit
# command printed. Same CPUs and memory as the main protocol B runs (results/e0_tasks.txt). Queue them after the
# main protocol B runs.
set -euo pipefail

FOLDS=${FOLDS:-"0 1 2 3 4"}
SEEDS=${SEEDS:-"0 1 2"}
PROTOCOLS=${PROTOCOLS:-"A B"}
SETS=${SETS:-"core ladder reference side"}
BIG_THREADS=${BIG_THREADS:-4}
DATASET=ciciot2023
CACHE=${FQML_CACHE_DIR:-data/interim/e0_cache}

if [ -f fqml/data/preprocess.py ]; then OUTDIR=results/e0; INPUTS="DATA-6"; DATA6=1
else OUTDIR=results/e0_standin; INPUTS="stand-in (DATA-6 not in this checkout: first-pass results, never reported)"; DATA6=0; fi
OUTARG=""
if [ -n "${E0_OUTDIR:-}" ]; then OUTDIR=${E0_OUTDIR%/}; OUTARG=" --out-dir $OUTDIR"; fi

TASKS=results/e0_tasks.txt; BIG=results/e0_tasks_big.txt; WARM=results/e0_warmup.txt
: > "$TASKS"; : > "$BIG"; : > "$WARM"
n_done=0; n_wait=0; n_nosettings=0; n_nosens=0
declare -A no_settings=() no_sens_settings=()

# Settings: "model features rows_per_type layers train_shots". Variant names follow fqml.exp.e0.Setting.variant.
core="vqc:top8:5000 vqc_lin:top8:5000 vqc_noent:top8:5000 mlp_p64:top8:5000 mlp_p120:top8:5000 rff:top8:5000"
ladder="mlp_p128:top8:5000 mlp_p256:top8:5000 mlp_p512:top8:5000 mlp_p1000:top8:5000 mlp_p3000:top8:5000"
reference=""
for m in lr mlp_large xgb rf; do for f in top8 all; do for n in 5000 50000; do reference+=" $m:$f:$n"; done; done; done
SENS_SET=noTotRate; SENS_EXCLUDE="IAT,Number,Tot sum,Rate"     # fqml.exp.e0.EXCLUDE_SETS
SIDE="vqc:top8:5000:2:0 vqc:top8:5000:4:0 vqc:top8:20000:3:0 mlp_p64:top8:20000:3:0 vqc:top8:5000:3:1024 vqc_lin:top8:5000:3:1024"

variant() {   # model features rows layers shots [extra exclude set] -> variant
  local v="c8.$2"
  if [ "$3" != 5000 ]; then if [ $(( $3 % 1000 )) = 0 ]; then v+=".n$(( $3 / 1000 ))k"; else v+=".n$3"; fi; fi
  [ "$4" != 3 ] && v+=".L$4"
  [ "$5" != 0 ] && v+=".shots$5"
  [ -n "${6:-}" ] && v+=".$6"
  echo "$v"
}
done_run() { [ -f "$1" ] && grep -q '"status": *"done"' "$1"; }
tuning() { echo "$OUTDIR/tuning/E0-$DATASET-$1-$2-A-f$3.json"; }   # model base-variant fold

declare -A warm_needed=()
caches_ready() {   # protocol fold: twin mask (and stand-in inputs when DATA-6 is missing) for this fold
  compgen -G "$CACHE/twins_${DATASET}_$1_f$2_*.npy" > /dev/null || return 1
  [ "$DATA6" = 1 ] || compgen -G "$CACHE/standin_${DATASET}_$1_f$2_*.json" > /dev/null || return 1
}

emit() {   # protocol fold seed model features rows layers shots [extra exclude set]
  local p=$1 f=$2 s=$3 m=$4 feat=$5 n=$6 L=$7 sh=$8 x=${9:-}
  local v; v=$(variant "$m" "$feat" "$n" "$L" "$sh" "$x")
  local out="$OUTDIR/runs/E0-$DATASET-$m-$v-$p-f$f-s$s.json"
  if done_run "$out"; then n_done=$((n_done + 1)); return; fi
  # prerequisites
  local base; base=$(variant "$m" "$feat" "$([ "$n" = 20000 ] && echo 5000 || echo "$n")" 3 0)
  if [ "$p" = B ]; then
    for k in 0 1 2 3 4; do [ -f "$(tuning "$m" "$base" "$k")" ] || { n_wait=$((n_wait + 1)); return; }; done
  elif [ "$s" != 0 ] || [ "$v" != "$base" ]; then
    [ -f "$(tuning "$m" "$base" "$f")" ] || { n_wait=$((n_wait + 1)); return; }
  fi
  if [ -n "$x" ]; then
    if [ ! -f "results/preprocess/${DATASET}_${p}_f${f}.$x.json" ]; then
      no_sens_settings["$f"]=1; n_nosens=$((n_nosens + 1)); return
    fi
  elif [ "$DATA6" = 1 ] && [ ! -f "results/preprocess/${DATASET}_${p}_f${f}.json" ]; then
    no_settings["$p $f"]=1; n_nosettings=$((n_nosettings + 1)); return
  fi
  if ! caches_ready "$p" "$f"; then warm_needed["$p $f"]=1; n_wait=$((n_wait + 1)); return; fi
  local cmd="python -m fqml.exp.e0 --model $m --features $feat --protocol $p --fold $f --seed $s --rows-per-type $n$OUTARG"
  [ "$L" != 3 ] && cmd+=" --layers $L"
  [ "$sh" != 0 ] && cmd+=" --train-shots $sh"
  [ -n "$x" ] && cmd+=" --exclude $x"
  case $m in
    xgb|rf) if [ "$n" = 50000 ]; then echo "$cmd --threads $BIG_THREADS" >> "$BIG"; return; fi; cmd+=" --threads 2" ;;
    lr) cmd+=" --threads 2" ;;
    *) cmd+=" --threads 1" ;;      # PyTorch models: 1 thread per run (D2)
  esac
  echo "$cmd" >> "$TASKS"
}

for p in $PROTOCOLS; do
  for f in $FOLDS; do
    for g in $SETS; do
      case $g in
        core) list=$core ;;
        ladder) [ "$p" = A ] || continue; list=$ladder ;;      # the ladder runs under protocol A only (PREREG_E0 4)
        reference) list=$reference ;;
        side) continue ;;
        sens)                                                   # protocol B only, DATA-6 inputs only
          if [ "$p" = B ] && [ "$DATA6" = 1 ]; then
            for item in $core; do
              IFS=: read -r m feat n <<< "$item"
              for s in $SEEDS; do emit B "$f" "$s" "$m" "$feat" "$n" 3 0 "$SENS_SET"; done
            done
          fi
          continue ;;
        *) echo "unknown group $g" >&2; exit 1 ;;
      esac
      for item in $list; do
        IFS=: read -r m feat n <<< "$item"
        for s in $SEEDS; do emit "$p" "$f" "$s" "$m" "$feat" "$n" 3 0; done
      done
    done
    # side checks: protocol A, seed 0, the N = 5,000 tuned setting (D11 part 2, E5)
    if [ "$p" = A ] && [[ " $SETS " == *" side "* ]] && [[ " $SEEDS " == *" 0 "* ]]; then
      for item in $SIDE; do IFS=: read -r m feat n L sh <<< "$item"; emit A "$f" 0 "$m" "$feat" "$n" "$L" "$sh"; done
    fi
  done
done

for key in "${!warm_needed[@]}"; do
  read -r p f <<< "$key"
  echo "python -m fqml.exp.e0 --model mlp_p64 --protocol $p --fold $f --seed 0 --smoke --threads 1" >> "$WARM"
done
sort -o "$WARM" "$WARM"

nt=$(wc -l < "$TASKS"); nb=$(wc -l < "$BIG"); nw=$(wc -l < "$WARM")
echo "Inputs: $INPUTS -> $OUTDIR"
echo "Ready: $nt normal + $nb big runs; finished: $n_done; waiting on earlier runs or caches: $n_wait"
if [ "$n_nosettings" -gt 0 ]; then
  echo "Skipped $n_nosettings runs: no DATA-6 settings file for $(printf '%s\n' "${!no_settings[@]}" | sort | sed 's/^\(.\) \(.*\)/\1 f\2/' | paste -sd, -)"
  echo "  fit them first: python -m fqml.data.preprocess --dataset $DATASET --protocol <A|B> --fold <k>"
fi
if [ "$n_nosens" -gt 0 ]; then
  echo "Skipped $n_nosens sensitivity runs: no $SENS_SET settings file for B $(printf 'f%s\n' "${!no_sens_settings[@]}" | sort | paste -sd, -)"
  for f in $(printf '%s\n' "${!no_sens_settings[@]}" | sort); do
    echo "  fit it first: python -m fqml.data.preprocess --dataset $DATASET --protocol B --fold $f --exclude \"$SENS_EXCLUDE\" --suffix .$SENS_SET"
  done
fi
if [[ " $SETS " == *" sens "* ]] && [ "$DATA6" = 0 ]; then
  echo "Set sens skipped: it needs DATA-6 inputs (the runner refuses the stand-in with --exclude)"
fi
if [ "$nw" -gt 0 ]; then
  echo "First build the caches ($nw warm-up runs; %1 if $CACHE has no keys_*.npy yet, otherwise %4):"
  echo "  FQML_REPO=$PWD TASKS=$WARM sbatch --array=0-$((nw - 1))%1 scripts/workstation/e0_grid.sbatch"
  echo "then run this script again."
fi
[ "$nt" -gt 0 ] && echo "  FQML_REPO=$PWD sbatch --array=0-$((nt - 1))%8 scripts/workstation/e0_grid.sbatch"
[ "$nb" -gt 0 ] && echo "  FQML_REPO=$PWD TASKS=$BIG sbatch --cpus-per-task=$BIG_THREADS --mem=48G --array=0-$((nb - 1))%2 scripts/workstation/e0_grid.sbatch"
exit 0
