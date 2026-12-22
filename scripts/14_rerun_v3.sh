#!/usr/bin/env bash
# ESORICS 2027 - step 14: all simulations again with the corrected simulator (v3), one after another,
# in the background: UGR'16 main run and its five sensitivity runs, then CESNET-TimeSeries24.
#   bash 14_rerun_v3.sh                  -> starts in the background, safe to close PuTTY
#   tail -n 5 ~/esorics/logs/v3.log      -> progress
# When finished, everything is packed into ~/v3_results.tar.
set -uo pipefail
BASE="$HOME/esorics"
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LOG="$BASE/logs/v3.log"
OUT="$BASE/results/v3"
PIDF="$BASE/logs/v3.pid"
mkdir -p "$BASE/code" "$BASE/results" "$BASE/logs"
if [ -f "$HERE/08_sim.py" ] && ! [ "$HERE/08_sim.py" -ef "$BASE/code/08_sim.py" ]; then
  cp "$HERE/08_sim.py" "$BASE/code/08_sim.py"
fi

if [ "${1:-}" != "--worker" ]; then
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "The v3 runs are already going. Progress: tail -n 5 $LOG"; exit 0
  fi
  for p in "$BASE"/logs/*.pid; do
    [ -f "$p" ] && [ "$p" != "$PIDF" ] && kill -0 "$(cat "$p")" 2>/dev/null && {
      echo "Another job is still running ($p). Wait for it to finish."; exit 1; }
  done
  [ -f "$BASE/data/panel/panel_5min.parquet" ] || { echo "ERROR: UGR'16 panel missing (07_build_panel.py)"; exit 1; }
  ls "$BASE"/data/cesnet/panel/*.parquet > /dev/null 2>&1 || { echo "ERROR: CESNET panel missing (13_cesnet_run.sh)"; exit 1; }
  grep -q -- "--dataset" "$BASE/code/08_sim.py" || { echo "ERROR: 08_sim.py is the old version; copy the new one first"; exit 1; }
  setsid nohup bash "$HERE/$(basename "$0")" --worker > /dev/null 2>&1 < /dev/null &
  echo $! > "$PIDF"
  sleep 1
  echo "Started in the background (8 runs, one after another). You can close PuTTY."
  echo "Progress:  tail -n 5 $LOG"
  exit 0
fi

SENS="--variants static/none,sliding/none,sliding/review:pop:90,sliding/strict:pop:90 --ramp-days 0,14,28,-1"
CESV="--variants static/none,sliding/none,filtered/none,sliding/review:pop:28,sliding/review:pop:90,sliding/review:pop:180,sliding/review:host:90,sliding/strict:pop:90"
RUNS=(
  "ugr_main:"
  "ugr_seed2028:--seed 2028 $SENS"
  "ugr_W7:--W 7 $SENS"
  "ugr_W28:--W 28 $SENS"
  "ugr_k025:--kappa 0.25 $SENS"
  "ugr_k1:--kappa 1.0 $SENS"
  "ces_main:--dataset cesnet $CESV --ramp-days 0,7,14,28,56,112,-1"
  "ces_seed2028:--dataset cesnet --seed 2028 $SENS"
)

rm -rf "$OUT"; mkdir -p "$OUT"
echo "=== v3 start $(date) ===" > "$LOG"
for r in "${RUNS[@]}"; do
  name="${r%%:*}"; extra="${r#*:}"
  echo "--- $name start $(date)" >> "$LOG"
  # shellcheck disable=SC2086
  "$BASE/venv/bin/python" -W ignore "$BASE/code/08_sim.py" --out "$OUT/$name" --victims 200 $extra \
      > "$BASE/logs/v3_$name.log" 2>&1
  code=$?
  cp "$BASE/logs/v3_$name.log" "$OUT/$name/" 2>/dev/null
  echo "--- $name exit code $code at $(date)" >> "$LOG"
done
tar -cf "$HOME/v3_results.tar" -C "$BASE/results" v3
echo "packed: $HOME/v3_results.tar" >> "$LOG"
rm -f "$PIDF"
