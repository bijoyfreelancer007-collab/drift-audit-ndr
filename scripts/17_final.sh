#!/usr/bin/env bash
# ESORICS 2027 - step 17: (a) a third detector family, a per-host autoencoder, on UGR'16 and CESNET;
# (b) a fully causal setting: detector thresholds AND the audit limit fitted on the first 28 evaluated
# days only.
#   bash 17_final.sh                     -> starts in the background, safe to close PuTTY
#   tail -n 5 ~/esorics/logs/final.log   -> progress
# When finished, everything is packed into ~/final_results.tar.
set -uo pipefail
BASE="$HOME/esorics"
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LOG="$BASE/logs/final.log"
OUT="$BASE/results/final"
PIDF="$BASE/logs/final.pid"
mkdir -p "$BASE/code" "$BASE/results" "$BASE/logs"
if [ -f "$HERE/08_sim.py" ] && ! [ "$HERE/08_sim.py" -ef "$BASE/code/08_sim.py" ]; then
  cp "$HERE/08_sim.py" "$BASE/code/08_sim.py"
fi

if [ "${1:-}" != "--worker" ]; then
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "The final runs are already going. Progress: tail -n 5 $LOG"; exit 0
  fi
  for p in "$BASE"/logs/*.pid; do
    [ -f "$p" ] && [ "$p" != "$PIDF" ] && kill -0 "$(cat "$p")" 2>/dev/null && {
      echo "Another job is still running ($p). Wait for it to finish."; exit 1; }
  done
  [ -f "$BASE/data/panel/panel_5min.parquet" ] || { echo "ERROR: UGR'16 panel missing (07_build_panel.py)"; exit 1; }
  ls "$BASE"/data/cesnet/panel/*.parquet > /dev/null 2>&1 || { echo "ERROR: CESNET panel missing (13_cesnet_run.sh)"; exit 1; }
  grep -q -- "--audit-cal-days" "$BASE/code/08_sim.py" || { echo "ERROR: 08_sim.py is the old version; copy the new one first"; exit 1; }
  setsid nohup bash "$HERE/$(basename "$0")" --worker > /dev/null 2>&1 < /dev/null &
  echo $! > "$PIDF"
  sleep 1
  echo "Started in the background (4 runs, one after another, about 1-2 hours). You can close PuTTY."
  echo "Progress:  tail -n 5 $LOG"
  exit 0
fi

AE="--dets ae --variants static/none,sliding/none,filtered/none,sliding/review:pop:90,sliding/strict:pop:90"
CAUSAL="--cal-days 28 --audit-cal-days 28 --variants static/none,sliding/none,sliding/review:pop:90,sliding/strict:pop:90"
RUNS=(
  "ugr_ae:$AE --ramp-days 0,7,14,28,56,-1"
  "ces_ae:--dataset cesnet $AE --ramp-days 0,7,14,28,56,112,-1"
  "ugr_causal:$CAUSAL --ramp-days 0,14,28,56,-1"
  "ces_causal:--dataset cesnet $CAUSAL --ramp-days 0,14,28,56,112,-1"
)

rm -rf "$OUT"; mkdir -p "$OUT"
echo "=== final runs start $(date) ===" > "$LOG"
for r in "${RUNS[@]}"; do
  name="${r%%:*}"; extra="${r#*:}"
  echo "--- $name start $(date)" >> "$LOG"
  # shellcheck disable=SC2086
  "$BASE/venv/bin/python" -W ignore "$BASE/code/08_sim.py" --out "$OUT/$name" --victims 200 $extra \
      > "$BASE/logs/final_$name.log" 2>&1
  code=$?
  cp "$BASE/logs/final_$name.log" "$OUT/$name/" 2>/dev/null
  echo "--- $name exit code $code at $(date)" >> "$LOG"
done
tar -cf "$HOME/final_results.tar" -C "$BASE/results" final
echo "packed: $HOME/final_results.tar" >> "$LOG"
rm -f "$PIDF"
