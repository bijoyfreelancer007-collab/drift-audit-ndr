#!/usr/bin/env bash
# ESORICS 2027 - step 15: two baseline defences (trimmed and clipped retraining) next to the drift
# audit, and causal thresholds (set on the first 28 evaluated days only), on UGR'16 and CESNET.
#   bash 15_defences.sh                  -> starts in the background, safe to close PuTTY
#   tail -n 5 ~/esorics/logs/def.log     -> progress
# When finished, everything is packed into ~/def_results.tar.
set -uo pipefail
BASE="$HOME/esorics"
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LOG="$BASE/logs/def.log"
OUT="$BASE/results/def"
PIDF="$BASE/logs/def.pid"
mkdir -p "$BASE/code" "$BASE/results" "$BASE/logs"
if [ -f "$HERE/08_sim.py" ] && ! [ "$HERE/08_sim.py" -ef "$BASE/code/08_sim.py" ]; then
  cp "$HERE/08_sim.py" "$BASE/code/08_sim.py"
fi

if [ "${1:-}" != "--worker" ]; then
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "The defence runs are already going. Progress: tail -n 5 $LOG"; exit 0
  fi
  for p in "$BASE"/logs/*.pid; do
    [ -f "$p" ] && [ "$p" != "$PIDF" ] && kill -0 "$(cat "$p")" 2>/dev/null && {
      echo "Another job is still running ($p). Wait for it to finish."; exit 1; }
  done
  [ -f "$BASE/data/panel/panel_5min.parquet" ] || { echo "ERROR: UGR'16 panel missing (07_build_panel.py)"; exit 1; }
  ls "$BASE"/data/cesnet/panel/*.parquet > /dev/null 2>&1 || { echo "ERROR: CESNET panel missing (13_cesnet_run.sh)"; exit 1; }
  grep -q -- "--cal-days" "$BASE/code/08_sim.py" || { echo "ERROR: 08_sim.py is the old version; copy the new one first"; exit 1; }
  setsid nohup bash "$HERE/$(basename "$0")" --worker > /dev/null 2>&1 < /dev/null &
  echo $! > "$PIDF"
  sleep 1
  echo "Started in the background (6 runs, one after another, about 1 hour). You can close PuTTY."
  echo "Progress:  tail -n 5 $LOG"
  exit 0
fi

DEF="--variants static/none,sliding/none,filtered/none,trimmed/none,clipped/none,sliding/review:pop:90"
STRONG="--trim-q 0.25 --clip-k 2.0 --variants static/none,sliding/none,trimmed/none,clipped/none"
CAL="--cal-days 28 --variants static/none,sliding/none,filtered/none,sliding/review:pop:90,sliding/strict:pop:90"
RUNS=(
  "ugr_def:$DEF --ramp-days 0,7,14,28,56"
  "ces_def:--dataset cesnet $DEF --ramp-days 0,7,14,28,56,112"
  "ugr_strong:$STRONG --ramp-days 0,14,28,56"
  "ces_strong:--dataset cesnet $STRONG --ramp-days 0,14,28,56,112"
  "ugr_cal28:$CAL --ramp-days 0,14,28,56"
  "ces_cal28:--dataset cesnet $CAL --ramp-days 0,14,28,56,112"
)

rm -rf "$OUT"; mkdir -p "$OUT"
echo "=== defences start $(date) ===" > "$LOG"
for r in "${RUNS[@]}"; do
  name="${r%%:*}"; extra="${r#*:}"
  echo "--- $name start $(date)" >> "$LOG"
  # shellcheck disable=SC2086
  "$BASE/venv/bin/python" -W ignore "$BASE/code/08_sim.py" --out "$OUT/$name" --victims 200 $extra \
      > "$BASE/logs/def_$name.log" 2>&1
  code=$?
  cp "$BASE/logs/def_$name.log" "$OUT/$name/" 2>/dev/null
  echo "--- $name exit code $code at $(date)" >> "$LOG"
done
tar -cf "$HOME/def_results.tar" -C "$BASE/results" def
echo "packed: $HOME/def_results.tar" >> "$LOG"
rm -f "$PIDF"
