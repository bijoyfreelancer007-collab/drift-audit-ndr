#!/usr/bin/env python3
"""ESORICS 2027 - step 10: dataset statistics for the paper's data table.

Sums the per-week summary.json files written by process_week.py:
flows, label counts, malformed rows dropped and time range, for the whole of UGR'16
and for the four calibration months used in the paper (weeks before 27 June 2016).

    python3 ~/esorics/code/10_dataset_stats.py
Prints a short table.
"""
import glob
import json
import os
from collections import Counter

BASE = os.path.expanduser("~/esorics/data/ugr16")
CAL_END = "2016-06-27"

weeks = []
for f in sorted(glob.glob(os.path.join(BASE, "*", "summary.json"))):
    with open(f) as fh:
        weeks.append(json.load(fh))
weeks.sort(key=lambda w: w.get("ts_min", ""))


def total(ws):
    lab = Counter()
    for w in ws:
        lab.update(w.get("labels", {}))
    return {
        "weeks": len(ws),
        "flows": sum(int(w.get("rows", 0)) for w in ws),
        "malformed_dropped": sum(int(w.get("malformed_rows_dropped", 0)) for w in ws),
        "bad_rows_skipped": sum(int(w.get("bad_rows_skipped", 0)) for w in ws),
        "weeks_without_malformed_field": sum("malformed_rows_dropped" not in w for w in ws),
        "first": min((w.get("ts_min", "") for w in ws), default=""),
        "last": max((w.get("ts_max", "") for w in ws), default=""),
        "max_internal_hosts_in_a_week": max((int(w.get("internal_hosts_seen", 0)) for w in ws), default=0),
        "labels": dict(lab.most_common()),
    }


cal = [w for w in weeks if w.get("ts_min", "") < CAL_END]
out = {"all_weeks": total(weeks), "calibration_weeks": total(cal),
       "per_week": [[w.get("week"), w.get("ts_min"), int(w.get("rows", 0))] for w in weeks]}
for k in ("all_weeks", "calibration_weeks"):
    t = out[k]
    print(f"== {k}: {t['weeks']} weeks, {t['flows']:,} flows, {t['first']} .. {t['last']}, "
          f"malformed dropped {t['malformed_dropped']} (+{t['bad_rows_skipped']} wrong-column-count rows; "
          f"{t['weeks_without_malformed_field']} weeks lack the field), max internal hosts/week {t['max_internal_hosts_in_a_week']:,}")
    for lab, n in t["labels"].items():
        print(f"   {lab:<22s}{n:>16,d}")
with open(os.path.expanduser("~/dataset_stats.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("saved ~/dataset_stats.json")
