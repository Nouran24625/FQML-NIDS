#!/bin/bash
# Download CICIoMT2024 (WiFI_and_MQTT/attacks/CSV/train + test, and README.pdf) from CIC, one file at a time.
# Login node, lowest CPU and I/O priority, 8 MB/s cap. Keeps CIC's folder structure under data/raw/ciciomt2024/.
# Log: one line per file -> time, relative path, bytes, ok|failed|skipped (+ reason). The cookie is never printed.
# Stops at the first failure (the cookie may have expired). Re-running skips files that are already present and valid.
#
#   bash download_ciciomt2024.sh          (run inside tmux)
#   DRY_RUN=1 bash download_ciciomt2024.sh  (only list where each file would go; no network, no writes)
set -uo pipefail

BASE="https://cicresearch.ca/IOTDataset/CICIoMT2024"
HERE="$(cd "$(dirname "$0")" && pwd)"
LINKS="$HERE/links.tsv"
DEST="/pool/home/sheghaf.320230169/ganna-work/FQML-NIDS/data/raw/ciciomt2024"
LOG="$HERE/download.log"
COOKIES="$HOME/.cic_cookies.txt"

[ -r "$COOKIES" ] || { echo "cookie file not readable: $COOKIES"; exit 1; }
[ -r "$LINKS" ] || { echo "link list not found: $LINKS"; exit 1; }
[ -n "${DRY_RUN:-}" ] || mkdir -p "$DEST"

log() { printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" "$3" | tee -a "$LOG"; }

# Checks that a downloaded file is what it claims to be. Echoes the reason on failure.
check_csv() {   # header line with commas, not an HTML page or the "Registration required" message
  local f=$1 first start
  [ -s "$f" ] || { echo "empty file"; return 1; }
  start=$(head -c 4096 "$f" | tr -d '\0')       # read first, then grep: no early-exit pipe under pipefail
  grep -qi -e '<html' -e '<!doctype' -e 'registration required' <<< "$start" && { echo "HTML or registration page"; return 1; }
  first=$(head -n 1 "$f" | tr -d '\r')
  [[ "$first" == *,* ]] || { echo "first line has no commas"; return 1; }
  [[ "$first" =~ [A-Za-z] ]] || { echo "first line is not a header"; return 1; }
  return 0
}
check_pdf() {
  local f=$1
  [ -s "$f" ] || { echo "empty file"; return 1; }
  [ "$(head -c 5 "$f")" = "%PDF-" ] || { echo "not a PDF"; return 1; }
  return 0
}

n=0; total=$(wc -l < "$LINKS")
while IFS=$'\t' read -r _ link; do
  n=$((n + 1))
  # The link comes from CIC's page: accept only the expected shapes, decode %2F to /, refuse anything else.
  rel=${link#download.php?file=}
  rel=${rel//%2F//}
  if [ "$rel" != "README.pdf" ] && ! [[ "$rel" =~ ^WiFI_and_MQTT/attacks/CSV/(train|test)/[A-Za-z0-9_.-]+\.csv$ ]]; then
    log "$rel" 0 "failed (unexpected link, not downloaded)"; exit 1
  fi
  [[ "$rel" == *..* ]] && { log "$rel" 0 "failed (path contains ..)"; exit 1; }

  out="$DEST/$rel"; part="$out.part"
  if [ -n "${DRY_RUN:-}" ]; then echo "[$n/$total] $BASE/$link -> $out"; continue; fi
  if [ "$rel" = README.pdf ]; then checker=check_pdf; else checker=check_csv; fi

  if [ -f "$out" ] && reason=$($checker "$out"); then
    log "$rel" "$(stat -c %s "$out")" "skipped (already present and valid)"; continue
  fi

  mkdir -p "$(dirname "$out")"
  echo "[$n/$total] $rel" >&2
  if ! nice -n 19 ionice -c3 curl -fL --retry 3 --limit-rate 8M -sS -A "Mozilla/5.0" \
        -b "$COOKIES" -o "$part" "$BASE/$link"; then
    log "$rel" "$(stat -c %s "$part" 2>/dev/null || echo 0)" "failed (curl error)"; rm -f "$part"; exit 1
  fi
  if ! reason=$($checker "$part"); then
    log "$rel" "$(stat -c %s "$part")" "failed ($reason; the cookie may have expired)"; rm -f "$part"; exit 1
  fi
  mv "$part" "$out"
  log "$rel" "$(stat -c %s "$out")" "ok"
done < "$LINKS"

echo "Done: $n files listed; see $LOG" >&2
