#!/usr/bin/env bash
# ESORICS 2027 - step 4: fetch all UGR'16 weeks from the Hugging Face mirror, verify each archive
# (SHA-256), turn it into compact tables with process_week.py, then delete the raw archive.
#
#   bash 04_ugr16_pipeline.sh          -> quick self-test (about 1 minute), then runs in the background
#   bash 05_status.sh                  -> progress
#   bash 06_stop.sh                    -> stop (safe; running it again resumes where it stopped)
#
# Disk: at most 2 raw archives (<= 31 GB) at a time; results ~6 GB in total.
set -uo pipefail
BASE="${ESORICS_BASE:-$HOME/esorics}"
RAW="$BASE/data/raw"
OUT="$BASE/data/ugr16"
LOGD="$BASE/logs"
LOG="$LOGD/pipeline.log"
CODE="$BASE/code/process_week.py"
HF="https://huggingface.co/datasets/mehedi107/ugr-16/resolve/main"
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
SELF="$HERE/$(basename "$0")"
mkdir -p "$RAW" "$OUT" "$LOGD" "$BASE/code"

WEEKS=(
  calibration/march/week3/march_week3_csv.tar.gz
  calibration/march/week4/march_week4_csv.tar.gz
  calibration/march/week5/march_week5_csv.tar.gz
  calibration/april/week2/april_week2_csv.tar.gz
  calibration/april/week3/april_week3_csv.tar.gz
  calibration/april/week4/april_week4_csv.tar.gz
  calibration/april/week5/april_week5_csv.tar.gz
  calibration/may/week1/may_week1_csv.tar.gz
  calibration/may/week2/may_week2_csv.tar.gz
  calibration/may/week3/may_week3_csv.tar.gz
  calibration/may/week4/may_week4_csv.tar.gz
  calibration/may/week5/may_week5_csv.tar.gz
  calibration/may/week6/may_week6_csv.tar.gz
  calibration/june/week1/june_week1_csv.tar.gz
  calibration/june/week2/june_week2_csv.tar.gz
  calibration/june/week3/june_week3_csv.tar.gz
  calibration/june/week4/june_week4_csv.tar.gz
  test/july/week5/july_week5_csv.tar.gz
  test/august/week1/august_week1_csv.tar.gz
  test/august/week2/august_week2_csv.tar.gz
  test/august/week3/august_week3_csv.tar.gz
  test/august/week4/august_week4_csv.tar.gz
  test/august/week5/august_week5_csv.tar.gz
)
[ -n "${UGR_WEEKS:-}" ] && read -r -a WEEKS <<< "$UGR_WEEKS"   # for testing a subset

PY=python3
[ -f "$BASE/venv/bin/activate" ] && PY="$BASE/venv/bin/python"

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
name_of() { basename "$1" _csv.tar.gz; }

# ---------------------------------------------------------------- foreground part
if [ "${1:-}" != "--worker" ]; then
  if [ -f "$LOGD/pipeline.pid" ] && kill -0 "$(cat "$LOGD/pipeline.pid")" 2>/dev/null; then
    echo "Already running (pid $(cat "$LOGD/pipeline.pid")). Progress: bash 05_status.sh"; exit 0
  fi
  if [ -f "$HERE/process_week.py" ] && ! [ "$HERE/process_week.py" -ef "$CODE" ]; then
    cp "$HERE/process_week.py" "$CODE"
  fi
  [ -f "$CODE" ] || { echo "ERROR: process_week.py not found (copy it next to this script)"; exit 1; }
  echo "== self-test: download 40 MB, process 500k rows =="
  ST="$BASE/data/selftest"; rm -rf "$ST"; mkdir -p "$ST"
  if ! curl -sSL --fail -r 0-41943039 -o "$ST/part.tgz" "$HF/${WEEKS[0]}"; then
    echo "ERROR: cannot download from huggingface.co"; exit 1
  fi
  tar -xzOf "$ST/part.tgz" 2>/dev/null | head -n 500000 > "$ST/rows.csv"
  if ! "$PY" "$CODE" --input "$ST/rows.csv" --week selftest --out "$ST/out" 2> "$ST/err.txt"; then
    echo "ERROR: processing self-test failed:"; tail -n 20 "$ST/err.txt"; exit 1
  fi
  "$PY" - "$ST/out/summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print(f"   rows {s['rows']:,}  time {s['ts_min']} -> {s['ts_max']}  internal hosts {s['internal_hosts_seen']}  OK")
PY
  rm -rf "$ST"
  rm -f "$RAW"/*.failed
  echo "== self-test passed; starting the full run in the background =="
  setsid nohup bash "$SELF" --worker > "$LOGD/pipeline.out" 2>&1 < /dev/null &
  echo $! > "$LOGD/pipeline.pid"
  sleep 2
  echo "Started (pid $(cat "$LOGD/pipeline.pid")). You can close PuTTY now."
  echo "Progress any time:  bash 05_status.sh"
  exit 0
fi

# ---------------------------------------------------------------- background worker
log "=== pipeline start (pid $$) ==="

download() {
  local p="$1" n f hdr sha size got free need
  n=$(name_of "$p"); f="$RAW/$n.tar.gz"
  hdr=$(curl -sIL --max-time 60 --retry 5 "$HF/$p")
  sha=$(printf '%s\n' "$hdr" | grep -i '^x-linked-etag' | tail -1 | tr -d '\r"' | awk '{print $2}')
  size=$(printf '%s\n' "$hdr" | grep -i '^x-linked-size' | tail -1 | tr -d '\r' | awk '{print $2}')
  if [ -z "$sha" ] || [ -z "$size" ]; then log "ERROR no checksum/size for $n"; return 1; fi
  while :; do
    free=$(df --output=avail -B1 "$RAW" | tail -1)
    got=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
    need=$(( size - got + 3000000000 ))
    [ "$free" -gt "$need" ] && break
    log "waiting for free disk space before $n"; sleep 300
  done
  for attempt in 1 2 3 4 5 6; do
    got=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
    if [ "$got" -lt "$size" ]; then
      log "download $n ($(( size / 1000000 )) MB) attempt $attempt, have $(( got / 1000000 )) MB"
      curl -sSL --fail -C - --retry 30 --retry-delay 20 --retry-all-errors \
           --speed-limit 50000 --speed-time 180 -o "$f.part" "$HF/$p" 2>> "$LOG"
      got=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
    fi
    if [ "$got" -gt "$size" ]; then log "file too big, restarting $n"; rm -f "$f.part"; continue; fi
    if [ "$got" -lt "$size" ]; then log "incomplete $n ($got/$size), retrying in 60 s"; sleep 60; continue; fi
    log "verify sha256 $n"
    if [ "$(sha256sum "$f.part" | awk '{print $1}')" = "$sha" ]; then
      mv "$f.part" "$f"; touch "$RAW/$n.ready"; log "ready $n"; return 0
    fi
    log "checksum mismatch $n, downloading again"; rm -f "$f.part"
  done
  return 1
}

downloader() {
  local p n
  for p in "${WEEKS[@]}"; do
    n=$(name_of "$p")
    [ -e "$OUT/$n/DONE" ] && continue
    [ -e "$RAW/$n.ready" ] && continue
    if [ -e "$RAW/$n.tar.gz" ]; then rm -f "$RAW/$n.procfailed"; touch "$RAW/$n.ready"; continue; fi
    while [ "$(find "$RAW" -maxdepth 1 -name '*.ready' | wc -l)" -ge 2 ]; do sleep 60; done
    download "$p" || { log "GIVING UP download of $n (will retry on next start)"; touch "$RAW/$n.failed"; }
  done
  log "downloader finished"
}

processor() {
  local p n t0
  for p in "${WEEKS[@]}"; do
    n=$(name_of "$p")
    [ -e "$OUT/$n/DONE" ] && continue
    while [ ! -e "$RAW/$n.ready" ] && [ ! -e "$RAW/$n.failed" ]; do sleep 30; done
    if [ -e "$RAW/$n.failed" ]; then log "skip $n (download failed)"; continue; fi
    log "process $n"
    t0=$(date +%s)
    rm -rf "$OUT/$n.tmp"
    if tar -xzOf "$RAW/$n.tar.gz" | "$PY" "$CODE" --week "$n" --out "$OUT/$n.tmp" 2>> "$LOG"; then
      touch "$OUT/$n.tmp/DONE"; rm -rf "$OUT/$n"; mv "$OUT/$n.tmp" "$OUT/$n"
      rm -f "$RAW/$n.tar.gz" "$RAW/$n.ready"
      log "DONE $n in $(( ($(date +%s) - t0) / 60 )) min, results $(du -sh "$OUT/$n" | cut -f1)"
    else
      log "ERROR processing $n - archive kept, continuing with the next week"
      mv "$RAW/$n.ready" "$RAW/$n.procfailed"
    fi
  done
  log "processor finished"
}

downloader &
DPID=$!
processor
wait "$DPID"
log "=== pipeline end: $(find "$OUT" -maxdepth 2 -name DONE | wc -l) of ${#WEEKS[@]} weeks done ==="
rm -f "$LOGD/pipeline.pid"
