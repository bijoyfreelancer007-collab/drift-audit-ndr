#!/usr/bin/env bash
# ESORICS 2027 - step 16: check the paper's detectors against UGR'16's real labelled traffic
# (July-August 2016), in the background.
#   bash 16_label_run.sh                   -> starts in the background, safe to close PuTTY
#   tail -n 5 ~/esorics/logs/labels.log    -> progress
# When finished, the results are packed into ~/labels_results.tar.
set -uo pipefail
BASE="$HOME/esorics"
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LOG="$BASE/logs/labels.log"
OUT="$BASE/results/labels"
PIDF="$BASE/logs/labels.pid"
mkdir -p "$BASE/code" "$BASE/results" "$BASE/logs"
for f in 08_sim.py 16_label_check.py; do
  if [ -f "$HERE/$f" ] && ! [ "$HERE/$f" -ef "$BASE/code/$f" ]; then cp "$HERE/$f" "$BASE/code/$f"; fi
done

if [ "${1:-}" != "--worker" ]; then
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "The label check is already running. Progress: tail -n 5 $LOG"; exit 0
  fi
  for p in "$BASE"/logs/*.pid; do
    [ -f "$p" ] && [ "$p" != "$PIDF" ] && kill -0 "$(cat "$p")" 2>/dev/null && {
      echo "Another job is still running ($p). Wait for it to finish."; exit 1; }
  done
  [ -f "$BASE/data/panel/panel_5min.parquet" ] || { echo "ERROR: UGR'16 panel missing (07_build_panel.py)"; exit 1; }
  [ -f "$BASE/code/16_label_check.py" ] || { echo "ERROR: 16_label_check.py missing; copy it first"; exit 1; }
  setsid nohup bash "$HERE/$(basename "$0")" --worker > /dev/null 2>&1 < /dev/null &
  echo $! > "$PIDF"
  sleep 1
  echo "Started in the background (one run, about 10-20 minutes). You can close PuTTY."
  echo "Progress:  tail -n 5 $LOG"
  exit 0
fi

rm -rf "$OUT"; mkdir -p "$OUT"
echo "=== label check start $(date) ===" > "$LOG"
"$BASE/venv/bin/python" -W ignore "$BASE/code/16_label_check.py" --out "$OUT" >> "$LOG" 2>&1
code=$?
cp "$LOG" "$OUT/labels.log"
echo "--- exit code $code at $(date)" >> "$LOG"
tar -cf "$HOME/labels_results.tar" -C "$BASE/results" labels
echo "packed: $HOME/labels_results.tar" >> "$LOG"
rm -f "$PIDF"
