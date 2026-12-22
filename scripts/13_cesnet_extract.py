#!/usr/bin/env python3
"""ESORICS 2027 - step 13: per-host hourly panel from CESNET-TimeSeries24 (second dataset).

CESNET-TimeSeries24 (Koumar et al., Scientific Data 2025; Zenodo record 13382427, CC BY 4.0) holds
per-IP time series of 40 weeks of the CESNET3 ISP network (9 Oct 2023 - 14 Jul 2024) at 10-minute,
1-hour and 1-day aggregation. ip_addresses_full.tar.gz is 40 GB; this script never stores it. It reads
the archive as a stream (from Zenodo, or from a local file), keeps only the 1-hour files of a fixed
pseudo-random subset of IP ids (crc32 bucket), and of those only the persistently active hosts, and
writes them as parquet parts. It stops as soon as the 1-hour section of the archive has ended.

    python3 13_cesnet_extract.py                                   # stream ip_addresses_full from Zenodo
    python3 13_cesnet_extract.py --src ip_addresses_sample.tar.gz  # local file (test)

Outputs in --out: panel/part-*.parquet (host, id_time, all hourly columns), hosts.csv (every scanned
IP with its activity), meta.json.
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
import urllib.request
import zlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

URL = "https://zenodo.org/records/13382427/files/ip_addresses_full.tar.gz?download=1"
START = "2023-10-09T00:00:00Z"   # id_time 0 (hourly, continuous)
N_HOURS = 6718
N_DAYS = 280


class Counting(io.RawIOBase):
    """Wraps a byte stream and counts what has been read (for progress)."""
    def __init__(self, f):
        self.f, self.n = f, 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.f.read(len(b))
        k = len(data)
        b[:k] = data
        self.n += k
        return k


def open_src(src):
    if src.startswith("http"):
        req = urllib.request.Request(src, headers={"User-Agent": "esorics-research-pipeline"})
        return urllib.request.urlopen(req, timeout=120)
    return open(src, "rb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=URL)
    ap.add_argument("--out", default=os.path.expanduser("~/esorics/data/cesnet"))
    ap.add_argument("--keep-per-mille", type=int, default=80, help="share of IP ids scanned (crc32 bucket)")
    ap.add_argument("--min-day-frac", type=float, default=0.7, help="persistently active: active on this share of days")
    ap.add_argument("--part-hosts", type=int, default=250)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "panel"), exist_ok=True)
    for f in os.listdir(os.path.join(args.out, "panel")):
        os.remove(os.path.join(args.out, "panel", f))
    t0 = time.time()
    raw = Counting(open_src(args.src))
    stream = io.BufferedReader(raw, buffer_size=1 << 20)
    hosts, buf, nbuf, part = [], [], 0, 0
    seen_hourly = scanned = kept = 0
    stopped_early = False
    order = []

    def flush():
        nonlocal buf, nbuf, part
        if not buf:
            return
        tbl = pa.Table.from_pandas(pd.concat(buf, ignore_index=True), preserve_index=False)
        pq.write_table(tbl, os.path.join(args.out, "panel", f"part-{part:04d}.parquet"), compression="zstd")
        part += 1
        buf, nbuf = [], 0

    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            agg = next((p for p in parts if p.startswith("agg_")), None)
            if agg is None:
                continue
            if not order or order[-1] != agg:
                order.append(agg)
                print(f"section {agg} starts after {raw.n / 1e9:.2f} GB", flush=True)
            if agg != "agg_1_hour":
                if seen_hourly:
                    stopped_early = True
                    break
                continue
            seen_hourly += 1
            if seen_hourly % 5000 == 0:
                print(f"  hourly files {seen_hourly:,}  scanned {scanned:,}  kept {kept:,}  "
                      f"read {raw.n / 1e9:.2f} GB  {time.time() - t0:.0f} s", flush=True)
            if not parts[-1].endswith(".csv"):
                continue
            ip = int(parts[-1][:-4])
            if zlib.crc32(str(ip).encode()) % 1000 >= args.keep_per_mille:
                continue
            scanned += 1
            x = pd.read_csv(io.BytesIO(tar.extractfile(m).read()))
            act = x[x.n_flows > 0]
            days = np.bincount((act.id_time.values // 24).astype(int), minlength=N_DAYS)
            rec = {"ip": ip, "rows": len(x), "active_hours": len(act),
                   "days_any": float((days >= 1).mean()), "days_ge4h": float((days >= 4).mean()),
                   "days_ge12h": float((days >= 12).mean()),
                   "med_flows_h": float(act.n_flows.median()) if len(act) else 0.0,
                   "med_bytes_h": float(act.n_bytes.median()) if len(act) else 0.0}
            rec["kept"] = rec["days_any"] >= args.min_day_frac
            hosts.append(rec)
            if rec["kept"]:
                kept += 1
                x.insert(0, "host", np.int64(ip))
                x["id_time"] = x["id_time"].astype(np.int32)
                buf.append(x)
                nbuf += 1
                if nbuf >= args.part_hosts:
                    flush()
    flush()
    pd.DataFrame(hosts).to_csv(os.path.join(args.out, "hosts.csv"), index=False)
    meta = {"src": args.src, "start": START, "n_hours": N_HOURS, "n_days": N_DAYS,
            "keep_per_mille": args.keep_per_mille, "min_day_frac": args.min_day_frac,
            "hourly_files_seen": seen_hourly, "scanned": scanned, "kept": kept, "parts": part,
            "sections_in_order": order, "stopped_after_hourly_section": stopped_early,
            "gb_read": round(raw.n / 1e9, 3), "seconds": round(time.time() - t0)}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    if seen_hourly == 0:
        sys.exit("no 1-hour files found")


if __name__ == "__main__":
    main()
