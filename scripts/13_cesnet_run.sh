#!/usr/bin/env bash
# ESORICS 2027 - step 13: build the CESNET-TimeSeries24 hourly panel on the server, in the background.
#   bash 13_cesnet_run.sh                 -> starts in the background, safe to close PuTTY
#   tail -n 5 ~/esorics/logs/cesnet.log   -> progress
# Streams ip_addresses_full.tar.gz (40 GB) from Zenodo without storing it and keeps only the 1-hour
# files of about 8% of the IP ids; the panel (well under 1 GB) goes to ~/esorics/data/cesnet/.
# When finished, a small summary is packed into ~/cesnet_meta.tar.
set -uo pipefail
BASE="$HOME/esorics"
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LOG="$BASE/logs/cesnet.log"
PIDF="$BASE/logs/cesnet.pid"
OUT="$BASE/data/cesnet"
mkdir -p "$BASE/code" "$BASE/logs" "$OUT"
if [ -f "$HERE/13_cesnet_extract.py" ] && ! [ "$HERE/13_cesnet_extract.py" -ef "$BASE/code/13_cesnet_extract.py" ]; then
  cp "$HERE/13_cesnet_extract.py" "$BASE/code/13_cesnet_extract.py"
fi

if [ "${1:-}" != "--worker" ]; then
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "The CESNET extraction is already running. Progress: tail -n 5 $LOG"; exit 0
  fi
  free_gb=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc '0-9')
  if [ "${free_gb:-0}" -lt 5 ]; then echo "ERROR: only ${free_gb} GB free; need at least 5 GB"; exit 1; fi
  setsid nohup bash "$HERE/$(basename "$0")" --worker > /dev/null 2>&1 < /dev/null &
  echo $! > "$PIDF"
  sleep 1
  echo "Started in the background (${free_gb} GB free). You can close PuTTY."
  echo "Progress:  tail -n 5 $LOG"
  exit 0
fi

echo "=== start $(date) ===" > "$LOG"
ok=0
for attempt in 1 2 3; do
  echo "--- attempt $attempt $(date)" >> "$LOG"
  if "$BASE/venv/bin/python" -u "$BASE/code/13_cesnet_extract.py" --out "$OUT" >> "$LOG" 2>&1; then
    ok=1; break
  fi
  echo "--- attempt $attempt failed; waiting 60 s" >> "$LOG"
  sleep 60
done
echo "=== finished ok=$ok $(date) ===" >> "$LOG"
if [ "$ok" = 1 ]; then
  cp "$LOG" "$OUT/"
  tar -cf "$HOME/cesnet_meta.tar" -C "$OUT" hosts.csv meta.json cesnet.log
  echo "packed: $HOME/cesnet_meta.tar" >> "$LOG"
fi
rm -f "$PIDF"
