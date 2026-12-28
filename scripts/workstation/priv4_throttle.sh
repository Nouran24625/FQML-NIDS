#!/usr/bin/env bash
# Keeps a PRIV-4 array from crowding out E0 (docs/notes/PRIV4_plan.md section 6). Owner: Nouran.
#   nohup bash scripts/workstation/priv4_throttle.sh <array job id> > results/priv4_logs/throttle.log 2>&1 &
# Every 60 s: if any job of this account other than the PRIV-4 array is queued or running (the E0 grid, Kareem's
# federated grid, ...; tasks are matched by their array id, squeue %F), the array's concurrency is set to 4 (ArrayTaskThrottle) and stays there. Touches nothing
# but the given array. Ends when the array has no task left.
set -uo pipefail
JOB=${1:?usage: priv4_throttle.sh <array job id>}
LIMIT=${LIMIT:-4}
dropped=0
echo "$(date '+%F %T') watching array $JOB; drops to %$LIMIT when another job of $USER appears"
while squeue -h -j "$JOB" 2>/dev/null | grep -q .; do
  others=$(squeue -h -u "$USER" -o '%F %i %j %T' | awk -v j="$JOB" '$1 != j' | head -5)
  if [ "$dropped" -eq 0 ] && [ -n "$others" ]; then
    if scontrol update JobId="$JOB" ArrayTaskThrottle="$LIMIT"; then
      dropped=1
      echo "$(date '+%F %T') other jobs present, array $JOB set to %$LIMIT:"
      echo "$others"
    else
      echo "$(date '+%F %T') scontrol update failed; trying again in 60 s"
    fi
  fi
  sleep 60
done
echo "$(date '+%F %T') array $JOB finished; watcher ends"
