#!/bin/bash
# Run GPU jobs strictly one at a time. Usage: scripts/gpu_queue.sh <queue_file>
# Each line of the queue file is a shell command; lines are consumed in order (new lines may be appended while running).
# Waits for any job given by a PID in the file "wait_pid" (if present) before starting.
Q="$1"; DONE="$Q.done"; touch "$DONE"
[ -f "$Q.wait_pid" ] && while kill -0 "$(cat "$Q.wait_pid")" 2>/dev/null; do sleep 20; done
while true; do
  n_done=$(wc -l < "$DONE"); n_tot=$(grep -c . "$Q" || true)
  if [ "$n_done" -ge "$n_tot" ]; then sleep 30; n_tot=$(grep -c . "$Q" || true); [ "$n_done" -ge "$n_tot" ] && break; continue; fi
  cmd=$(grep . "$Q" | sed -n "$((n_done+1))p")
  echo "[$(date +%H:%M)] start: $cmd" >> "$Q.log"
  bash -c "$cmd" >> "$Q.log" 2>&1
  echo "$cmd" >> "$DONE"
  echo "[$(date +%H:%M)] done" >> "$Q.log"
done
