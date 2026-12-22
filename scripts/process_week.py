#!/usr/bin/env python3
"""Stream one UGR'16 weekly CSV (on stdin, no header) into compact research tables.

Usage:  tar -xzOf april_week3_csv.tar.gz | python process_week.py --week april_week3 --out DIR

Outputs written to DIR:
  global_1min.parquet    network-wide additive counts per minute (all flows)
  hosts_5min.parquet     per-internal-host features per 5-minute window, for ALL internal hosts:
                         additive counts plus exact distinct counts (peers, ports).
                         Rows are complete windows because input is time-sorted; if a flow ever
                         arrives late a (host, win_start) pair can repeat -> group and sum
                         (distinct counts then become an upper bound; summary.json reports how many).
  flows_sampled.parquet  every flow touching a fixed hash-sample of internal hosts (default 1/32),
                         kept raw so features can be recomputed exactly after injecting attack flows
  summary.json           counts, time range, labels, timings

Internal network of UGR'16 = 42.219.0.0/16 (anonymised ISP address space).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

COLS = ["te", "td", "sa", "da", "sp", "dp", "pr", "flg", "fwd", "stos", "pkt", "byt", "label"]
LABELS = ["background", "blacklist", "anomaly-spam", "anomaly-sshscan", "anomaly-udpscan",
          "dos", "scan11", "scan44", "nerisbotnet"]
NONBG = LABELS[1:]
G_PORTS = [21, 22, 23, 25, 53, 80, 110, 123, 137, 139, 143, 161, 443, 445, 993, 995,
           1433, 3306, 3389, 5060, 8080]
H_PORTS = [22, 23, 25, 53, 80, 443, 445, 3389]
INTERNAL = (42 << 8) | 219          # 42.219.0.0/16
HOST_WIN = 300                       # seconds
KNUTH = np.uint64(2654435761)
NUM = ["ts", "td", "sa", "da", "sp", "dp", "fwd", "stos", "pkt", "byt"]
STR = ["pr", "flg", "label"]


def ip_to_u32(arr):
    """Vectorised dotted-quad -> uint32. Raises ValueError/ArrowInvalid on a malformed address."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    parts = pc.split_pattern(arr, pattern=".")
    lens = pc.list_value_length(parts).to_numpy(zero_copy_only=False)
    if not (lens == 4).all():
        raise ValueError("malformed IP address")
    o = pc.cast(pc.list_flatten(parts), pa.uint32()).to_numpy().reshape(-1, 4)
    return ((o[:, 0] << 24) | (o[:, 1] << 16) | (o[:, 2] << 8) | o[:, 3]).astype(np.uint32)


RX = {"td": r"^[0-9]{1,12}(\.[0-9]+)?$",
      "sa": r"^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$",
      "da": r"^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$",
      "sp": r"^[0-9]{1,5}$", "dp": r"^[0-9]{1,5}$", "fwd": r"^[0-9]{1,5}$", "stos": r"^[0-9]{1,5}$",
      "pkt": r"^[0-9]{1,18}$", "byt": r"^[0-9]{1,18}$"}


def to_frame(col):
    """Convert one batch of text columns. Raises if any value is malformed."""
    F = {"ts": pc.cast(col["te"], pa.timestamp("s")).cast(pa.int64()).to_numpy(zero_copy_only=False),
         "td": pc.cast(col["td"], pa.float64()).to_numpy(zero_copy_only=False)}
    for c in ("sp", "dp", "fwd", "stos"):
        F[c] = pc.cast(col[c], pa.int32()).to_numpy(zero_copy_only=False)
    for c in ("pkt", "byt"):
        F[c] = pc.cast(col[c], pa.int64()).to_numpy(zero_copy_only=False)
    F["sa"] = ip_to_u32(col["sa"])
    F["da"] = ip_to_u32(col["da"])
    for c in STR:
        F[c] = col[c]
    return F


def valid_rows(col):
    """Boolean mask of rows whose every field is well formed."""
    m = pc.is_valid(pc.strptime(col["te"], format="%Y-%m-%d %H:%M:%S", unit="s", error_is_null=True))
    for c, rx in RX.items():
        m = pc.and_(m, pc.fill_null(pc.match_substring_regex(col[c], rx), False))
    return m


def sampled(ip, bits):
    h = (ip.astype(np.uint64) * KNUTH) & np.uint64(0xFFFFFFFF)
    return (h >> np.uint64(32 - bits)) == 0


def str_mask(col, fn):
    """Evaluate fn once per distinct string value; return per-row boolean array."""
    d = pc.dictionary_encode(col)
    vals = d.dictionary.to_pylist()
    idx = pc.fill_null(d.indices, len(vals)).to_numpy(zero_copy_only=False)
    return np.array([bool(fn(v)) for v in vals] + [False])[idx] if len(vals) else np.zeros(len(col), bool)


def grouped(keys, metrics, distinct=None):
    """Sum metrics per key; distinct: name -> values whose distinct count per key is wanted."""
    uk, inv = np.unique(keys, return_inverse=True)
    inv = inv.ravel()
    k = len(uk)
    out = {}
    for name, w in metrics.items():
        if w is None:
            out[name] = np.bincount(inv, minlength=k)
        elif w.dtype == bool:
            out[name] = np.bincount(inv[w], minlength=k)
        else:
            out[name] = np.bincount(inv, weights=w, minlength=k)
    for name, v in (distinct or {}).items():
        u = np.unique((inv.astype(np.int64) << 32) | v.astype(np.int64))
        out[name] = np.bincount(u >> 32, minlength=k)
    return pd.DataFrame(out, index=uk)


def take(F, mask):
    idx = None
    G = {}
    for c in NUM:
        G[c] = F[c][mask]
    for c in STR:
        if idx is None:
            idx = pa.array(np.nonzero(mask)[0])
        G[c] = pc.take(F[c], idx)
    return G


def concat(A, B):
    return {c: (np.concatenate([A[c], B[c]]) if c in NUM else pa.concat_arrays([A[c], B[c]])) for c in A}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--input", default="/dev/stdin")
    ap.add_argument("--sample-bits", type=int, default=5, help="host sample = 1/2^bits (5 -> 1/32)")
    ap.add_argument("--block-mb", type=int, default=128)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    bad_rows = [0]

    def on_bad(row):
        bad_rows[0] += 1
        return "skip"

    src = pa.PythonFile(sys.stdin.buffer, mode="r") if args.input in ("-", "/dev/stdin") else args.input
    reader = pcsv.open_csv(
        src,
        read_options=pcsv.ReadOptions(column_names=COLS, block_size=args.block_mb << 20, use_threads=True),
        parse_options=pcsv.ParseOptions(invalid_row_handler=on_bad),
        convert_options=pcsv.ConvertOptions(column_types={c: pa.string() for c in COLS}),
    )

    flow_schema = pa.schema([("ts", pa.int64()), ("td", pa.float32()), ("sa", pa.uint32()), ("da", pa.uint32()),
                             ("sp", pa.uint16()), ("dp", pa.uint16()), ("pr", pa.string()), ("flg", pa.string()),
                             ("fwd", pa.uint8()), ("stos", pa.uint8()), ("pkt", pa.int64()), ("byt", pa.int64()),
                             ("label", pa.string())])
    fpath = os.path.join(args.out, "flows_sampled.parquet.tmp")
    hpath = os.path.join(args.out, "hosts_5min.parquet.tmp")
    fw = pq.ParquetWriter(fpath, flow_schema, compression="zstd")
    st = {"hw": None, "host_cols": None, "late": 0, "last_win": -1, "n_samp": 0, "n_proc": 0}
    g_parts = []
    label_counts = {}
    host_seen = np.zeros(65536, dtype=bool)
    tim = {"parse": 0.0, "ip": 0.0, "global": 0.0, "hosts": 0.0, "flows": 0.0}

    def process(F):
        n = len(F["ts"])
        if n == 0:
            return
        st["n_proc"] += n
        ts, td, sa, da, dp, pkt, byt = F["ts"], F["td"], F["sa"], F["da"], F["dp"], F["pkt"], F["byt"]
        t = time.time()
        tcp = str_mask(F["pr"], lambda v: v == "TCP")
        udp = str_mask(F["pr"], lambda v: v == "UDP")
        icmp = str_mask(F["pr"], lambda v: v is not None and v.startswith("ICMP"))
        syn_only = str_mask(F["flg"], lambda v: v == "....S.")
        rst = str_mask(F["flg"], lambda v: v is not None and len(v) == 6 and v[3] == "R")
        ld = pc.dictionary_encode(F["label"])
        lvals = ld.dictionary.to_pylist()
        lidx = pc.fill_null(ld.indices, len(lvals)).to_numpy(zero_copy_only=False)
        for v, c in zip(lvals, np.bincount(lidx, minlength=len(lvals))):
            label_counts[v] = label_counts.get(v, 0) + int(c)
        lab = {L: (lidx == lvals.index(L)) if L in lvals else np.zeros(n, bool) for L in LABELS}
        others = [i for i, v in enumerate(lvals) if v not in LABELS]
        lab_other = np.isin(lidx, others) if others else np.zeros(n, bool)

        int_sa = (sa >> 16) == INTERNAL
        int_da = (da >> 16) == INTERNAL
        host_seen[sa[int_sa] & 0xFFFF] = True
        host_seen[da[int_da] & 0xFFFF] = True

        # ---- global per-minute counts (all flows)
        gm = {"flows": None, "pkts": pkt.astype(np.float64), "bytes": byt.astype(np.float64), "dur": td,
              "tcp": tcp, "udp": udp, "icmp": icmp, "syn_only": syn_only, "rst": rst,
              "out": int_sa & ~int_da, "in": int_da & ~int_sa, "int": int_sa & int_da, "ext": ~int_sa & ~int_da,
              "pkt1": pkt == 1, "pkt2_3": (pkt >= 2) & (pkt <= 3), "pkt4_10": (pkt >= 4) & (pkt <= 10),
              "pkt_gt10": pkt > 10, "dp_hi": dp >= 1024, "lab_other": lab_other}
        for p in G_PORTS:
            gm[f"dp_{p}"] = dp == p
        for L in LABELS:
            gm[f"lab_{L}"] = lab[L]
        g_parts.append(grouped(ts // 60, gm))
        tim["global"] += time.time() - t

        # ---- per internal host, 5-minute windows (all internal hosts)
        t = time.time()
        win = ts // HOST_WIN
        frames = []
        for side, m, ip, peer, ext_peer in (("o", int_sa, sa, da, ~int_da), ("i", int_da, da, sa, ~int_sa)):
            keys = ((ip[m].astype(np.int64) & 0xFFFF) << 32) | win[m]
            hm = {f"{side}_flows": None, f"{side}_pkts": pkt[m].astype(np.float64),
                  f"{side}_bytes": byt[m].astype(np.float64), f"{side}_dur": td[m],
                  f"{side}_tcp": tcp[m], f"{side}_udp": udp[m], f"{side}_icmp": icmp[m],
                  f"{side}_syn": syn_only[m], f"{side}_rst": rst[m], f"{side}_pkt1": pkt[m] == 1,
                  f"{side}_ext": ext_peer[m], f"{side}_dp_hi": dp[m] >= 1024}
            for p in H_PORTS:
                hm[f"{side}_dp_{p}"] = dp[m] == p
            for L in NONBG:
                hm[f"{side}_lab_{L}"] = lab[L][m]
            dist = {f"{side}_npeer": peer[m], f"{side}_ndport": dp[m]}
            frames.append(grouped(keys, hm, dist))
        df = frames[0].join(frames[1], how="outer").fillna(0)
        if len(df):
            w = (df.index.values & 0xFFFFFFFF).astype(np.int64)
            st["late"] += int((w <= st["last_win"]).sum())
            st["last_win"] = max(st["last_win"], int(w.max()))
            if st["host_cols"] is None:
                st["host_cols"] = sorted(df.columns)
            tbl = {"host": ((INTERNAL << 16) | (df.index.values >> 32)).astype(np.uint32),
                   "win_start": w * HOST_WIN}
            for c in st["host_cols"]:
                v = df[c].values if c in df.columns else np.zeros(len(df))
                tbl[c] = v.astype(np.float32) if c.endswith("_dur") else np.rint(v).astype(np.int64)
            tb = pa.table(tbl)
            if st["hw"] is None:
                st["hw"] = pq.ParquetWriter(hpath, tb.schema, compression="zstd")
            st["hw"].write_table(tb)
        tim["hosts"] += time.time() - t

        # ---- raw flows of sampled internal hosts
        t = time.time()
        keep = (int_sa & sampled(sa, args.sample_bits)) | (int_da & sampled(da, args.sample_bits))
        k = int(keep.sum())
        if k:
            G = take(F, keep)
            fw.write_table(pa.table({
                "ts": G["ts"], "td": G["td"].astype(np.float32), "sa": G["sa"], "da": G["da"],
                "sp": G["sp"].astype(np.uint16), "dp": G["dp"].astype(np.uint16),
                "pr": G["pr"], "flg": G["flg"],
                "fwd": np.clip(G["fwd"], 0, 255).astype(np.uint8),
                "stos": np.clip(G["stos"], 0, 255).astype(np.uint8),
                "pkt": G["pkt"], "byt": G["byt"], "label": G["label"]}, schema=flow_schema))
            st["n_samp"] += k
        tim["flows"] += time.time() - t

    n_rows = nb = 0
    ts_min = ts_max = None
    carry = None
    n_malformed = 0
    bad_examples = []
    tp = time.time()
    for batch in reader:
        tim["parse"] += time.time() - tp
        if batch.num_rows == 0:
            tp = time.time()
            continue
        nb += 1
        n_rows += batch.num_rows
        col = {}
        for i, name in enumerate(COLS):
            a = batch.column(i)
            col[name] = a.combine_chunks() if isinstance(a, pa.ChunkedArray) else a
        t = time.time()
        try:
            F = to_frame(col)
        except (pa.ArrowInvalid, ValueError):
            ok = valid_rows(col)
            bad_idx = np.nonzero(~ok.to_numpy(zero_copy_only=False))[0]
            for j in bad_idx[:max(0, 5 - len(bad_examples))]:
                bad_examples.append(",".join(str(col[c][int(j)].as_py()) for c in COLS)[:200])
            n_malformed += len(bad_idx)
            col = {c: pc.filter(v, ok) for c, v in col.items()}
            F = to_frame(col)          # still failing here = a new kind of problem: stop this week
        tim["ip"] += time.time() - t
        if len(F["ts"]) == 0:
            tp = time.time()
            continue
        lo, hi = int(F["ts"].min()), int(F["ts"].max())
        ts_min = lo if ts_min is None else min(ts_min, lo)
        ts_max = hi if ts_max is None else max(ts_max, hi)
        if carry is not None:
            F = concat(carry, F)
        # keep the newest (possibly incomplete) 5-minute window for the next batch
        win = F["ts"] // HOST_WIN
        cut = win.max()
        m = win < cut
        carry = take(F, ~m)
        process(take(F, m) if not m.all() else F)

        if nb % 20 == 0:
            el = time.time() - t0
            print(f"[{args.week}] batches={nb} rows={n_rows/1e6:.1f}M  {n_rows/el/1e6:.2f}M rows/s  "
                  f"at {pd.Timestamp(ts_max, unit='s')}", file=sys.stderr, flush=True)
        tp = time.time()

    if carry is not None:
        process(carry)
    fw.close()
    if st["hw"] is not None:
        st["hw"].close()
    g = pd.concat(g_parts).fillna(0).groupby(level=0).sum()
    gt = {"minute_start": g.index.values.astype(np.int64) * 60}
    for c in sorted(g.columns):
        gt[c] = g[c].values.astype(np.float32) if c == "dur" else np.rint(g[c].values).astype(np.int64)
    pq.write_table(pa.table(gt), os.path.join(args.out, "global_1min.parquet"), compression="zstd")
    for p in (fpath, hpath):
        if os.path.exists(p):
            os.replace(p, p[:-4])

    s = {"week": args.week, "rows": n_rows, "rows_processed": st["n_proc"], "bad_rows_skipped": bad_rows[0],
         "malformed_rows_dropped": n_malformed, "malformed_examples": bad_examples,
         "batches": nb,
         "ts_min": str(pd.Timestamp(ts_min, unit="s")) if ts_min is not None else None,
         "ts_max": str(pd.Timestamp(ts_max, unit="s")) if ts_max is not None else None,
         "labels": label_counts, "internal_hosts_seen": int(host_seen.sum()),
         "sample_bits": args.sample_bits, "sampled_flow_rows": st["n_samp"], "late_host_rows": st["late"],
         "seconds": round(time.time() - t0, 1), "timing": {k: round(v, 1) for k, v in tim.items()}}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    print(json.dumps(s), file=sys.stderr, flush=True)
    if s["rows"] - n_malformed != s["rows_processed"]:
        sys.exit("row count mismatch")


if __name__ == "__main__":
    main()
