#!/bin/bash
# Download CICIoMT2024 (WiFI_and_MQTT/attacks/CSV/train + test, and README.pdf) from CIC, one file at a time
# (task DATA-8a). Login node, lowest CPU and I/O priority, 8 MB/s cap. Keeps CIC's folder structure under
# <repo>/data/raw/ciciomt2024/ (ignored by git). The file list is scripts/data/links.tsv (CIC's file paths only).
# Log: data/raw/ciciomt2024.download.log, one line per file -> time, relative path, bytes, ok|failed|skipped (+ reason).
# Stops at the first failure (the cookie may have expired). Re-running skips files that are already present and valid.
# Afterwards: python -m fqml.data.checksums verify raw/ciciomt2024 (or record it, for a new release).
#
# Before running: CIC serves the files only to a registered session.
#   1. Register on CIC's dataset page (https://www.unb.ca/cic/datasets/iomt-dataset-2024.html) in a browser, and copy
#      the value of the cookie named "Token" for cicresearch.ca from the browser's developer tools.
#   2. Save it into a file only you can read, without it appearing on screen or in the shell history:
#        read -rs -p "Paste the Token value, then Enter: " CICTOKEN; echo
#        (umask 077; printf '.cicresearch.ca\tTRUE\t/\tTRUE\t2147483647\tToken\t%s\n' "$CICTOKEN" > ~/.cic_cookies.txt)
#        unset CICTOKEN
#   3. Run the download, then delete the cookie: rm ~/.cic_cookies.txt
# The cookie is only passed to curl with -b; it is never printed or logged. Never commit it.
#
#   bash scripts/data/download_ciciomt2024.sh                    (from any clone; run inside tmux)
#   CIC_COOKIES=/path/to/cookies bash scripts/data/download_ciciomt2024.sh
#   DRY_RUN=1 bash scripts/data/download_ciciomt2024.sh          (list where each file would go; no network, no writes)
set -uo pipefail

BASE="https://cicresearch.ca/IOTDataset/CICIoMT2024"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(git -C "$HERE" rev-parse --show-toplevel)" || { echo "not inside a git clone: $HERE"; exit 1; }
LINKS="$ROOT/scripts/data/links.tsv"
DEST="$ROOT/data/raw/ciciomt2024"
LOG="$ROOT/data/raw/ciciomt2024.download.log"     # beside the data folder, so the fingerprint never includes it
COOKIES="${CIC_COOKIES:-$HOME/.cic_cookies.txt}"

[ -r "$LINKS" ] || { echo "link list not found: $LINKS"; exit 1; }
if [ -z "${DRY_RUN:-}" ]; then
  [ -r "$COOKIES" ] || { echo "cookie file not readable: $COOKIES (see the header of this script)"; exit 1; }
  mkdir -p "$DEST"
fi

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
