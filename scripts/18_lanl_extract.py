#!/usr/bin/env python3
"""ESORICS 2027 - step 18: LANL "Comprehensive, Multi-Source Cyber-Security Events" flows -> per-host hourly
features (an enterprise network; Kent 2015, doi:10.17021/1179829).

flows.txt.gz lines: time,duration,source computer,source port,destination computer,destination port,
protocol,packet count,byte count   (time in seconds from 1; ports anonymised except well-known ones)

Per host and hour (host as source = outbound, as destination = inbound):
  o_flows o_bytes o_pkts o_npeer o_ndport o_admin(22,23,445,3389) o_udp i_flows i_bytes i_npeer
Distinct counts are exact per hour. The file is read in chunks; rows of the last (possibly incomplete) hour
of a chunk are carried into the next one, so hourly distinct counts stay exact if the file is in time order
(rows that arrive after their hour was written are counted and reported, not merged).

    python3 18_lanl_extract.py --flows ~/esorics/data/lanl/flows.txt.gz \
        --redteam ~/esorics/data/lanl/redteam.txt.gz --out ~/esorics/data/lanl
writes panel.parquet, hosts.csv, meta.json
"""
import argparse
import gzip
import json
import os
import time

import numpy as np
import pandas as pd

COLS = ["time", "duration", "src", "sport", "dst", "dport", "proto", "pkts", "bytes"]
ADMIN = {"22", "23", "445", "3389"}
FEATS = ["o_flows", "o_bytes", "o_pkts", "o_npeer", "o_ndport", "o_admin", "o_udp", "i_flows", "i_bytes",
         "i_npeer"]


class Ids:
    def __init__(self):
        self.map = {}

    def __call__(self, names):
        out = np.empty(len(names), np.int64)
        m = self.map
        for i, n in enumerate(names):
            v = m.get(n)
            if v is None:
                v = len(m)
                m[n] = v
            out[i] = v
        return out


def aggregate(df):
    df = df.assign(adm=df.dport.isin(ADMIN).astype(np.int32), udp=(df.proto == 17).astype(np.int32))
    go = df.groupby(["hour", "s"], sort=False)
    o = pd.DataFrame({"o_flows": go.size(), "o_bytes": go.bytes.sum(), "o_pkts": go.pkts.sum(),
                      "o_npeer": go.d.nunique(), "o_ndport": go.dport.nunique(), "o_admin": go.adm.sum(),
                      "o_udp": go.udp.sum()})
    o.index.names = ["hour", "host"]
    gi = df.groupby(["hour", "d"], sort=False)
    i = pd.DataFrame({"i_flows": gi.size(), "i_bytes": gi.bytes.sum(), "i_npeer": gi.s.nunique()})
    i.index.names = ["hour", "host"]
    return o.join(i, how="outer").fillna(0).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flows", default=os.path.expanduser("~/esorics/data/lanl/flows.txt.gz"))
    ap.add_argument("--redteam", default=os.path.expanduser("~/esorics/data/lanl/redteam.txt.gz"))
    ap.add_argument("--out", default=os.path.expanduser("~/esorics/data/lanl"))
    ap.add_argument("--chunk", type=int, default=5_000_000)
    ap.add_argument("--max-rows", type=int, default=0, help="stop after this many rows (testing)")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    ids = Ids()
    parts, carry, written_upto, late, nrows = [], None, -1, 0, 0
    reader = pd.read_csv(args.flows, names=COLS, header=None, chunksize=args.chunk,
                         dtype={"time": np.int64, "duration": np.int64, "src": str, "sport": str, "dst": str,
                                "dport": str, "proto": np.int16, "pkts": np.int64, "bytes": np.int64})
    for ch in reader:
        nrows += len(ch)
        ch["hour"] = (ch.time.values - 1) // 3600
        ch["s"], ch["d"] = ids(ch.src.values), ids(ch.dst.values)
        ch = ch[["hour", "s", "d", "dport", "proto", "pkts", "bytes"]]
        if carry is not None:
            ch = pd.concat([carry, ch], ignore_index=True)
        stale = ch.hour.values <= written_upto
        if stale.any():
            late += int(stale.sum())
            ch = ch[~stale]
        last = ch.hour.max()
        carry = ch[ch.hour == last]
        done = ch[ch.hour < last]
        if len(done):
            parts.append(aggregate(done))
            written_upto = int(done.hour.max())
        print(f"  {nrows / 1e6:7.1f} M rows, up to hour {written_upto} ({written_upto / 24:.1f} days), "
              f"{len(ids.map)} names, {time.time() - t0:.0f}s", flush=True)
        if args.max_rows and nrows >= args.max_rows:
            break
    if carry is not None and len(carry):
        parts.append(aggregate(carry))
    panel = pd.concat(parts, ignore_index=True)
    # an hour split by the carry logic can appear twice only if the input is out of order; merge sums
    dup = panel.duplicated(["hour", "host"], keep=False)
    if dup.any():
        panel = panel.groupby(["hour", "host"], as_index=False)[FEATS].sum()
    panel = panel.astype({c: np.float32 for c in FEATS})
    panel["hour"] = panel.hour.astype(np.int32)
    panel["host"] = panel.host.astype(np.int32)
    panel.to_parquet(os.path.join(args.out, "panel.parquet"), index=False)

    names = pd.Series(list(ids.map.keys()), index=list(ids.map.values()), name="name")
    red = set()
    if os.path.exists(args.redteam):
        with gzip.open(args.redteam, "rt") as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 4:
                    red.update(p[2:4])
    D = int(panel.hour.max()) // 24 + 1
    o = panel[panel.o_flows > 0]
    per_day = o.groupby(["host", o.hour // 24]).size().rename("h").reset_index()
    hosts = pd.DataFrame({"host": names.index, "name": names.values})
    hosts["active_hours"] = hosts.host.map(o.groupby("host").size()).fillna(0).astype(int)
    hosts["days_any"] = hosts.host.map(per_day.groupby("host").size() / D).fillna(0)
    hosts["days_ge4h"] = hosts.host.map(per_day[per_day.h >= 4].groupby("host").size() / D).fillna(0)
    hosts["redteam"] = hosts.name.isin(red)
    hosts.to_csv(os.path.join(args.out, "hosts.csv"), index=False)
    meta = {"rows": nrows, "late_rows_not_merged": late, "names": len(ids.map), "days": D,
            "panel_rows": len(panel), "redteam_computers": len(red),
            "hosts_days_ge4h_0.7": int((hosts.days_ge4h >= 0.7).sum()),
            "hosts_days_any_0.7": int((hosts.days_any >= 0.7).sum()), "seconds": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
