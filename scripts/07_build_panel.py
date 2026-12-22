#!/usr/bin/env python3
"""ESORICS 2027 - step 7: choose the internal hosts to study and build the experiment panel.

Reads   ~/esorics/data/ugr16/<week>/hosts_5min.parquet   (all 23 weeks)
Writes  ~/esorics/data/panel/
          host_day.parquet        per host and day: active 5-min windows, flows, bytes, label counts
          host_summary.parquet    per host: activity in calibration (Mar-Jun) and test (Jul-Aug) periods
          panel_5min.parquet      every 5-min row of the selected hosts, all weeks, all columns
          dev_panel_5min.parquet  the same for 60 hosts spread over activity levels (small, for development)
          panel_meta.json         what was selected and why
          dev_bundle.tar          dev panel + summaries in one file (also copied to ~/dev_bundle.tar)

A host is "persistently active" if it sends traffic in at least 12 five-minute windows (1 hour)
on at least 70% of the calibration days. Note: a (host, win_start) pair can occur in two weekly
files at a week boundary; always group by (host, win_start) and sum when loading the panel.
"""
import glob
import json
import math
import os
import shutil
import sys
import tarfile
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BASE = os.environ.get("ESORICS_BASE", os.path.expanduser("~/esorics"))
SRC = os.path.join(BASE, "data", "ugr16")
OUT = os.path.join(BASE, "data", "panel")
CAL_END = int(pd.Timestamp("2016-06-27").timestamp())        # calibration = before this day (UTC)
ACTIVE_WINDOWS_PER_DAY = 12
SELECT_FRACTION = 0.70
MAX_HOSTS = 1500
DEV_HOSTS = 60
SEED = 2027


def ip(x):
    x = int(x)
    return f"{x >> 24 & 255}.{x >> 16 & 255}.{x >> 8 & 255}.{x & 255}"


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    weeks = [d for d in glob.glob(os.path.join(SRC, "*")) if os.path.exists(os.path.join(d, "DONE"))]
    weeks.sort(key=lambda d: json.load(open(os.path.join(d, "summary.json")))["ts_min"])     # time order
    if not weeks:
        sys.exit(f"no finished weeks in {SRC}")
    files = [os.path.join(w, "hosts_5min.parquet") for w in weeks]
    schema = pq.read_schema(files[0])
    lab_o = [c for c in schema.names if c.startswith("o_lab_")]
    lab_i = [c for c in schema.names if c.startswith("i_lab_")]
    print(f"[1/3] reading {len(files)} weeks for host activity ...", flush=True)

    parts, ranges = [], []
    for f in files:
        t = pq.read_table(f, columns=["host", "win_start", "o_flows", "o_bytes", "i_flows"] + lab_o + lab_i)
        df = t.to_pandas()
        df["day"] = (df["win_start"] // 86400).astype(np.int64)
        df["out_win"] = (df["o_flows"] > 0).astype(np.int64)
        df["o_lab_any"] = df[lab_o].sum(axis=1)
        df["i_lab_any"] = df[lab_i].sum(axis=1)
        g = df.groupby(["host", "day"]).agg(n_win=("win_start", "size"), n_out_win=("out_win", "sum"),
                                            o_flows=("o_flows", "sum"), o_bytes=("o_bytes", "sum"),
                                            i_flows=("i_flows", "sum"), o_lab_any=("o_lab_any", "sum"),
                                            i_lab_any=("i_lab_any", "sum")).reset_index()
        parts.append(g)
        ranges.append((os.path.basename(os.path.dirname(f)), int(df["win_start"].min()), int(df["win_start"].max())))
        del df, t
    hd = pd.concat(parts).groupby(["host", "day"], as_index=False).sum()
    hd.to_parquet(os.path.join(OUT, "host_day.parquet"), compression="zstd")

    cal_days = sorted(hd.loc[hd.day * 86400 < CAL_END, "day"].unique())
    test_days = sorted(hd.loc[hd.day * 86400 >= CAL_END, "day"].unique())
    hd["active"] = hd["n_out_win"] >= ACTIVE_WINDOWS_PER_DAY
    hd["cal"] = hd["day"] * 86400 < CAL_END
    act = hd[hd.active]
    hs = pd.DataFrame({
        "cal_active_days": act[act.cal].groupby("host").size(),
        "test_active_days": act[~act.cal].groupby("host").size(),
        "cal_med_daily_oflows": act[act.cal].groupby("host")["o_flows"].median(),
        "cal_obytes": hd[hd.cal].groupby("host")["o_bytes"].sum(),
        "cal_o_lab_any": hd[hd.cal].groupby("host")["o_lab_any"].sum(),
        "cal_i_lab_any": hd[hd.cal].groupby("host")["i_lab_any"].sum(),
        "test_o_lab_any": hd[~hd.cal].groupby("host")["o_lab_any"].sum(),
        "test_i_lab_any": hd[~hd.cal].groupby("host")["i_lab_any"].sum(),
        "days_seen": hd.groupby("host").size(),
    }).fillna(0)
    for c in hs.columns:
        if c != "cal_med_daily_oflows":
            hs[c] = hs[c].astype(np.int64)
    hs.index.name = "host"
    need = math.ceil(SELECT_FRACTION * len(cal_days))
    hs["selected"] = hs["cal_active_days"] >= need

    print(f"      calibration days with data: {len(cal_days)}   test days: {len(test_days)}")
    print(f"      internal addresses seen: {len(hs)}   with any outbound traffic: {(hs.cal_obytes > 0).sum()}")
    for fr in (0.3, 0.5, 0.7, 0.9):
        n = (hs.cal_active_days >= math.ceil(fr * len(cal_days))).sum()
        print(f"      active on >= {int(fr * 100)}% of calibration days: {n} hosts")

    sel = hs[hs.selected]
    if len(sel) > MAX_HOSTS:
        rng = np.random.default_rng(SEED)
        keep = rng.choice(sel.index.values, MAX_HOSTS, replace=False)
        hs.loc[~hs.index.isin(keep), "selected"] = False
        sel = hs[hs.selected]
        print(f"      capped to a random {MAX_HOSTS}")
    order = sel.sort_values("cal_med_daily_oflows").index.values
    idx = np.unique(np.linspace(0, len(order) - 1, min(DEV_HOSTS, len(order))).round().astype(int))
    dev = order[idx]
    hs["dev"] = hs.index.isin(dev)
    hs.reset_index().to_parquet(os.path.join(OUT, "host_summary.parquet"), compression="zstd")
    print(f"      SELECTED {len(sel)} hosts (>= {need} active days); {int((sel.cal_o_lab_any > 0).sum())} of them "
          f"sent labelled attack/blacklist flows in calibration, {int((sel.test_o_lab_any > 0).sum())} in test")
    q = sel["cal_med_daily_oflows"].quantile([0.1, 0.5, 0.9]).round().astype(int).tolist()
    print(f"      median outbound flows per active day (10th/50th/90th pct of hosts): {q}")

    print("[2/3] writing panel ...", flush=True)
    sel_arr = pa.array(sel.index.values.astype(np.uint32))
    dev_arr = pa.array(np.asarray(dev, dtype=np.uint32))
    pw = dw = None
    n_rows = n_dev = 0
    for f in files:
        t = pq.read_table(f)
        a = t.filter(pc.is_in(t["host"], value_set=sel_arr))
        b = a.filter(pc.is_in(a["host"], value_set=dev_arr))
        if pw is None:
            pw = pq.ParquetWriter(os.path.join(OUT, "panel_5min.parquet"), a.schema, compression="zstd")
            dw = pq.ParquetWriter(os.path.join(OUT, "dev_panel_5min.parquet"), b.schema, compression="zstd")
        pw.write_table(a)
        dw.write_table(b)
        n_rows += a.num_rows
        n_dev += b.num_rows
        del t, a, b
    pw.close()
    dw.close()

    overlaps = [f"{ranges[i][0]}/{ranges[i + 1][0]}" for i in range(len(ranges) - 1) if ranges[i][2] >= ranges[i + 1][1]]
    meta = {"weeks": [r[0] for r in ranges], "calibration_days": len(cal_days), "test_days": len(test_days),
            "active_rule": f">= {ACTIVE_WINDOWS_PER_DAY} outbound 5-min windows on >= {SELECT_FRACTION:.0%} of calibration days",
            "selected_hosts": int(len(sel)), "dev_hosts": [ip(h) for h in dev], "panel_rows": n_rows,
            "dev_rows": n_dev, "week_boundary_overlaps": overlaps, "cal_end_utc": "2016-06-27",
            "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(OUT, "panel_meta.json"), "w"), indent=1)
    print("[3/3] done")
    for f in ("panel_5min.parquet", "dev_panel_5min.parquet", "host_summary.parquet", "host_day.parquet"):
        print(f"      {f:<24} {os.path.getsize(os.path.join(OUT, f)) / 1e6:8.1f} MB")
    print(f"      panel rows {n_rows:,}   dev rows {n_dev:,}   weeks overlapping at boundaries: {len(overlaps)}")
    bundle = os.path.join(OUT, "dev_bundle.tar")
    with tarfile.open(bundle, "w") as tf:
        for f in ("dev_panel_5min.parquet", "host_summary.parquet", "host_day.parquet", "panel_meta.json"):
            tf.add(os.path.join(OUT, f), arcname=f)
    shutil.copy(bundle, os.path.expanduser("~/dev_bundle.tar"))
    print(f"      dev_bundle.tar {os.path.getsize(bundle) / 1e6:.1f} MB, also copied to ~/dev_bundle.tar")
    print(f"      time {meta['seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
