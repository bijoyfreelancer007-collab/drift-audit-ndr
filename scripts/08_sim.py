#!/usr/bin/env python3
"""ESORICS 2027 - step 8: slow poisoning of self-updating per-host NDR baselines, and a drift audit.

Reads the panel built by 07_build_panel.py (calibration months only), aggregates it to hourly
windows, and simulates day by day:
  detectors    d1  = per-host robust z-score on log features (UEBA/NDR-style entity baseline)
               pca = per-host PCA-subspace residual on the same features (multivariate)
  policies     static   = trained once on the first W days, never updated
               sliding  = retrained every day on the last W days
               filtered = retrained every day on the last W days, minus windows that alerted
  audit        none | strict | review: before each retraining, a population-relative CUSUM drift
               audit quarantines a host's new data when the host drifts upward, persistently, more
               than the population does. review = an analyst approves a flagged host after R days
               (worst case for the defence: the attacker's data then enter the baseline).
  attacker     controls one internal host, black box, adds traffic only in hours in which the host is
               already active, grows its level geometrically so that it reaches a goal level after T
               days (T = 0: at once), then holds it for HOLD days.
               exfil = bytes to one external server; scan = SMB sweep of new internal addresses.

Fair comparison: every (detector, policy) gets per-host thresholds that give the same benign alert
budget (default 1 alert per host per week) on its own no-attack run; audit variants reuse the
thresholds of the policy without audit, so any extra benign alerts they cause show up as cost.
The audit's CUSUM limit is set on non-victim hosts for a flag budget (default 1 per host per 28 days).
An alert counts as caused by the attack only if the same model would not have alerted on that hour
without the injected traffic. Every victim is an independent experiment (per-host models); population
statistics come only from non-victim hosts.

Outputs (in --out): runs.csv, summary.csv, gain.csv, benign_daily.csv, config.json
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE = ["o_flows", "o_bytes", "o_pkts", "o_npeer", "o_ndport", "o_ext", "o_syn", "o_rst",
        "o_admin", "o_dp_25", "o_udp", "i_flows", "i_bytes", "i_npeer"]
FEATS = BASE + ["o_int"]                    # o_int = o_flows - o_ext (derived after injection)
B = {f: i for i, f in enumerate(BASE)}
RISK = ["o_flows", "o_bytes", "o_npeer", "o_ndport", "o_ext", "o_int", "o_syn", "o_admin", "o_dp_25"]
RISK_IDX = [FEATS.index(f) for f in RISK]
SCEN = {"exfil": {"goal": 200e6, "a0_frac": 0.5},    # 200 MB per active hour to one external server
        "scan": {"goal": 300.0, "a0": 1.0, "a0_aware": 0.02}}   # 300 new internal SMB targets per active hour
GOAL = {"exfil": "o_bytes", "scan": "o_admin"}       # feature on which progress towards the goal is measured


# ------------------------------------------------------------------------------------------ data
def load(args):
    cols = ["host", "win_start", "o_flows", "o_bytes", "o_pkts", "o_npeer", "o_ndport", "o_ext", "o_syn",
            "o_rst", "o_dp_22", "o_dp_23", "o_dp_445", "o_dp_3389", "o_dp_25", "o_udp", "i_flows",
            "i_bytes", "i_npeer"]
    pf = pq.ParquetFile(args.panel)
    labs = [c for c in pf.schema_arrow.names if c.startswith("o_lab_")]
    cal_end = int(pd.Timestamp(args.cal_end).timestamp())
    agg = args.win_min // 5
    wpd = 288 // agg

    # pass 1: hosts, day coverage, and hosts not clean enough to be victims: any anomaly/attack label
    # in calibration, or more than 1% of outbound flows to blacklisted IPs (a few such contacts are common)
    wins, hosts, parts = set(), set(), []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["host", "win_start", "o_flows"] + labs).to_pandas()
        t = t[t.win_start < cal_end]
        wins.update(t.win_start.unique().tolist())
        hosts.update(t.host.unique().tolist())
        parts.append(t.groupby("host")[["o_flows"] + labs].sum())
    lab = pd.concat(parts).groupby(level=0).sum()
    other = [c for c in labs if c != "o_lab_blacklist"]
    bl = lab["o_lab_blacklist"] / lab["o_flows"].clip(lower=1) if "o_lab_blacklist" in lab else 0
    bad = set(lab.index[(lab[other].sum(axis=1) > 0) | (bl > args.max_blacklist_frac)].tolist())
    w = np.array(sorted(wins))
    cover = pd.Series(w // 86400).value_counts()
    days = np.array(sorted(cover[cover >= args.min_day_cover * 288].index))
    dpos = pd.Series(np.arange(len(days)), index=days)
    hosts = np.array(sorted(hosts))
    good = np.array([h for h in hosts if h not in bad])
    rng = np.random.default_rng(args.seed)
    nv = min(args.victims, len(good) // 2 if args.dev else len(good))
    victims = np.sort(rng.choice(good, nv, replace=False))
    vset = set(victims.tolist())
    pop = np.array([h for h in hosts if h not in vset])
    print(f"days with data {len(days)}  hosts {len(hosts)}  not clean {len(bad)}  "
          f"victims {len(victims)}  population {len(pop)}  window {args.win_min} min", flush=True)

    # pass 2: dense hourly arrays for victims; hourly sums for the population
    vpos = pd.Series(np.arange(len(victims)), index=victims)
    ppos = pd.Series(np.arange(len(pop)), index=pop)
    raw = np.zeros((len(victims), len(days), wpd, len(BASE)), np.float32)
    pparts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols).to_pandas()
        t = t[t.win_start < cal_end]
        t["day"] = t.win_start // 86400
        t = t[t.day.isin(dpos.index)]
        if not len(t):
            continue
        t["o_admin"] = t[["o_dp_22", "o_dp_23", "o_dp_445", "o_dp_3389"]].sum(axis=1)
        t["di"] = dpos.loc[t.day.values].values
        t["w"] = ((t.win_start % 86400) // 300) // agg
        v = t[t.host.isin(vset)]
        if len(v):
            np.add.at(raw, (vpos.loc[v.host.values].values, v.di.values, v.w.values),
                      v[BASE].values.astype(np.float32))         # sums 5-min rows and boundary duplicates
        p = t[~t.host.isin(vset)]
        if len(p):
            q = p[BASE].astype(np.float32)
            q["h"] = ppos.loc[p.host.values].values
            q["di"] = p.di.values
            q["w"] = p.w.values
            pparts.append(q.groupby(["h", "di", "w"], as_index=False).sum())
        del t
    p = pd.concat(pparts, ignore_index=True).groupby(["h", "di", "w"], as_index=False).sum()
    p = p[p.o_flows > 0]
    lp = np.log1p(np.concatenate([p[BASE].values, np.clip(p.o_flows - p.o_ext, 0, None).values[:, None]],
                                 axis=1).astype(np.float32))
    q = pd.DataFrame(lp, columns=FEATS)
    q["h"], q["di"] = p.h.values, p.di.values
    g = q.groupby(["h", "di"])
    cnt = g.size()
    med = g[FEATS].mean()[cnt >= args.min_active]                  # daily mean of log features
    P = np.full((len(pop), len(days), len(FEATS)), np.nan, np.float32)
    idx = med.index.to_frame(index=False)
    P[idx.h.values, idx.di.values, :] = med.values.astype(np.float32)
    return {"raw": raw, "days": days, "victims": victims, "pop_daily": P, "wpd": wpd}


def features(raw):
    """raw (..., len(BASE)) -> log features (..., len(FEATS))."""
    o_int = np.clip(raw[..., B["o_flows"]] - raw[..., B["o_ext"]], 0, None)
    return np.log1p(np.concatenate([raw, o_int[..., None]], axis=-1))


# ------------------------------------------------------------------- second dataset: CESNET-TimeSeries24
# Hourly per-IP series (13_cesnet_extract.py). The columns map onto features with the same meaning
# where they exist; CESNET has no port or internal/external split, so the scan is seen through new
# destination IPs, ports and ASNs. dir_ratio_* = share going out of the monitored IP (1 = all outgoing).
CES_BASE = ["o_flows", "o_bytes", "o_pkts", "o_npeer", "o_ndport", "o_nasn", "i_bytes", "i_pkts"]
CES_RISK = ["o_flows", "o_bytes", "o_pkts", "o_npeer", "o_ndport", "o_nasn"]
CES_START_DAY = int(pd.Timestamp("2023-10-09").timestamp() // 86400)   # id_time 0 = 2023-10-09 00:00 UTC
CES_COLS = ["host", "id_time", "n_flows", "n_packets", "n_bytes", "sum_n_dest_ip", "sum_n_dest_ports",
            "sum_n_dest_asn", "dir_ratio_packets", "dir_ratio_bytes"]


def ces_frame(t):
    o = pd.DataFrame({"host": t.host.values, "id_time": t.id_time.values.astype(np.int64)})
    o["o_flows"] = t.n_flows.values
    o["o_bytes"] = t.n_bytes.values * t.dir_ratio_bytes.values
    o["o_pkts"] = t.n_packets.values * t.dir_ratio_packets.values
    o["o_npeer"] = t.sum_n_dest_ip.values
    o["o_ndport"] = t.sum_n_dest_ports.values
    o["o_nasn"] = t.sum_n_dest_asn.values
    o["i_bytes"] = t.n_bytes.values * (1 - t.dir_ratio_bytes.values)
    o["i_pkts"] = t.n_packets.values * (1 - t.dir_ratio_packets.values)
    return o


def load_cesnet(args):
    import glob as _glob
    files = sorted(_glob.glob(os.path.join(args.panel, "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet parts in {args.panel}")
    hosts, hour_seen = set(), np.zeros(24 * 400, bool)
    for f in files:
        t = pq.read_table(f, columns=["host", "id_time", "n_flows"]).to_pandas()
        t = t[t.n_flows > 0]
        hosts.update(t.host.unique().tolist())
        hour_seen[t.id_time.unique()] = True
    hc = os.path.join(os.path.dirname(os.path.normpath(args.panel)), "hosts.csv")
    if args.ces_min_days4h > 0 and os.path.exists(hc):          # hosts active >= 4 hours on most days
        hs = pd.read_csv(hc)
        okh = set(hs.ip[hs.days_ge4h >= args.ces_min_days4h].tolist())
        print(f"[cesnet] {len(okh & hosts)} of {len(hosts)} hosts active >= 4 h on >= "
              f"{args.ces_min_days4h:.0%} of days", flush=True)
        hosts = hosts & okh
    cover = hour_seen.reshape(-1, 24).sum(axis=1)
    days_rel = np.flatnonzero(cover >= args.min_day_cover * 24)
    days = days_rel + CES_START_DAY
    dpos = pd.Series(np.arange(len(days)), index=days_rel)
    hosts = np.array(sorted(hosts))
    rng = np.random.default_rng(args.seed)
    nv = min(args.victims, len(hosts) // 2 if args.dev else len(hosts))
    victims = np.sort(rng.choice(hosts, nv, replace=False))
    vset = set(victims.tolist())
    pop = np.array([h for h in hosts if h not in vset])
    if args.max_pop and len(pop) > args.max_pop:
        pop = np.sort(rng.choice(pop, args.max_pop, replace=False))
    pset = set(pop.tolist())
    print(f"[cesnet] days with data {len(days)}  hosts {len(hosts)}  victims {len(victims)}  "
          f"population {len(pop)}  window 60 min", flush=True)
    vpos = pd.Series(np.arange(len(victims)), index=victims)
    ppos = pd.Series(np.arange(len(pop)), index=pop)
    raw = np.zeros((len(victims), len(days), 24, len(BASE)), np.float32)
    P = np.full((len(pop), len(days), len(FEATS)), np.nan, np.float32)
    for f in files:
        t = pq.read_table(f, columns=CES_COLS).to_pandas()
        t = t[(t.n_flows > 0) & (t.host.isin(vset) | t.host.isin(pset))]
        t = t[np.isin(t.id_time.values // 24, dpos.index.values)]
        if not len(t):
            continue
        x = ces_frame(t)
        di = dpos.loc[x.id_time.values // 24].values
        w = (x.id_time.values % 24).astype(int)
        v = x.host.isin(vset).values
        if v.any():
            raw[vpos.loc[x.host.values[v]].values, di[v], w[v]] = x.loc[v, BASE].values.astype(np.float32)
        p = ~v
        if p.any():
            q = pd.DataFrame(np.log1p(x.loc[p, BASE].values.astype(np.float32)), columns=FEATS)
            q["h"], q["di"] = ppos.loc[x.host.values[p]].values, di[p]
            g = q.groupby(["h", "di"])
            cnt = g.size()
            med = g[FEATS].mean()[cnt >= args.min_active]
            idx = med.index.to_frame(index=False)
            P[idx.h.values, idx.di.values, :] = med.values.astype(np.float32)
    return {"raw": raw, "days": days, "victims": victims, "pop_daily": P, "wpd": 24, "sub": 6}


def features_cesnet(raw):
    return np.log1p(raw)


def inject_cesnet(raw_d, act_d, level, scenario, sub):
    """As inject(), on CESNET features; sub = 6 ten-minute sub-windows per hour (the dest-IP, port and
    ASN columns are sums of per-10-minute distinct counts)."""
    x = raw_d.copy()
    L = (level[:, None] * act_d).astype(np.float32)
    on = (L > 0).astype(np.float32)
    if scenario == "exfil":
        conns = np.clip(np.ceil(L / 5e6), 1, sub) * on
        x[..., B["o_bytes"]] += L
        x[..., B["o_pkts"]] += L / 1400.0 + 2 * conns
        x[..., B["o_flows"]] += conns
        x[..., B["o_npeer"]] += conns
        x[..., B["o_ndport"]] += conns
        x[..., B["o_nasn"]] += conns
        x[..., B["i_pkts"]] += L / 1400.0 / 2
        x[..., B["i_bytes"]] += (L / 1400.0) * 60.0
    else:                                           # sweep of new internal addresses on one port
        base = np.floor(level)[:, None] * act_d
        frac = (level - np.floor(level))[:, None]
        rank = np.cumsum(act_d, axis=1) - 1
        nact = act_d.sum(axis=1, keepdims=True)
        extra = act_d & (rank < np.round(frac * nact))
        k = (base + extra).astype(np.float32)
        x[..., B["o_flows"]] += k
        x[..., B["o_npeer"]] += k
        x[..., B["o_ndport"]] += np.minimum(k, sub)
        x[..., B["o_nasn"]] += np.minimum(k, sub)
        x[..., B["o_pkts"]] += 2 * k
        x[..., B["o_bytes"]] += 120 * k
        x[..., B["i_pkts"]] += np.round(0.2 * k)
        x[..., B["i_bytes"]] += 100 * np.round(0.2 * k)
    return x


LANL_BASE = ["o_flows", "o_bytes", "o_pkts", "o_npeer", "o_ndport", "o_admin", "o_udp", "i_flows", "i_bytes",
             "i_npeer"]
LANL_RISK = ["o_flows", "o_bytes", "o_pkts", "o_npeer", "o_ndport", "o_admin"]


def load_lanl(args):
    """LANL enterprise flows, from 18_lanl_extract.py: panel.parquet (hour, host, LANL_BASE) and hosts.csv.
    Hosts active (as a source) for >= 4 hours on >= ces_min_days4h of the days; computers named in the
    red-team file are excluded."""
    pdir = args.panel if os.path.isdir(args.panel) else os.path.dirname(args.panel)
    panel = pd.read_parquet(os.path.join(pdir, "panel.parquet"))
    hs = pd.read_csv(os.path.join(pdir, "hosts.csv"))
    ok = hs[(hs.days_ge4h >= args.ces_min_days4h) & ~hs.redteam.astype(bool)]
    hosts = np.array(sorted(ok.host.unique()))
    print(f"[lanl] {len(hosts)} hosts active >= 4 h on >= {args.ces_min_days4h:.0%} of days "
          f"({int(hs.redteam.astype(bool).sum())} red-team computers excluded)", flush=True)
    hour_seen = np.zeros(int(panel.hour.max()) + 1, bool)
    hour_seen[panel.hour[panel.o_flows > 0].unique()] = True
    D_all = len(hour_seen) // 24
    cover = hour_seen[:D_all * 24].reshape(D_all, 24).sum(axis=1)
    days = np.flatnonzero(cover >= args.min_day_cover * 24)
    dpos = pd.Series(np.arange(len(days)), index=days)
    rng = np.random.default_rng(args.seed)
    nv = min(args.victims, len(hosts) // 2 if args.dev else len(hosts))
    victims = np.sort(rng.choice(hosts, nv, replace=False))
    vset = set(victims.tolist())
    pop = np.array([h for h in hosts if h not in vset])
    if args.max_pop and len(pop) > args.max_pop:
        pop = np.sort(rng.choice(pop, args.max_pop, replace=False))
    pset = set(pop.tolist())
    print(f"[lanl] days with data {len(days)}  hosts {len(hosts)}  victims {len(victims)}  "
          f"population {len(pop)}  window 60 min", flush=True)
    t = panel[(panel.o_flows > 0) & (panel.host.isin(vset) | panel.host.isin(pset))]
    t = t[np.isin(t.hour.values // 24, days)]
    di = dpos.loc[t.hour.values // 24].values
    w = (t.hour.values % 24).astype(int)
    v = t.host.isin(vset).values
    raw = np.zeros((len(victims), len(days), 24, len(BASE)), np.float32)
    vpos = pd.Series(np.arange(len(victims)), index=victims)
    raw[vpos.loc[t.host.values[v]].values, di[v], w[v]] = t.loc[v, BASE].values.astype(np.float32)
    P = np.full((len(pop), len(days), len(FEATS)), np.nan, np.float32)
    ppos = pd.Series(np.arange(len(pop)), index=pop)
    p = ~v
    q = pd.DataFrame(np.log1p(t.loc[p, BASE].values.astype(np.float32)), columns=FEATS)
    q["h"], q["di"] = ppos.loc[t.host.values[p]].values, di[p]
    g = q.groupby(["h", "di"])
    cnt = g.size()
    med = g[FEATS].mean()[cnt >= args.min_active]
    idx = med.index.to_frame(index=False)
    P[idx.h.values, idx.di.values, :] = med.values.astype(np.float32)
    return {"raw": raw, "days": days, "victims": victims, "pop_daily": P, "wpd": 24, "sub": 12}


def inject_lanl(raw_d, act_d, level, scenario, sub):
    """As inject(), on LANL features (exact hourly distinct counts). exfil: one flow per 5 MB (1..12 per
    hour) to one new peer; scan: k new internal targets per active hour on port 445."""
    x = raw_d.copy()
    L = (level[:, None] * act_d).astype(np.float32)
    on = (L > 0).astype(np.float32)
    if scenario == "exfil":
        conns = np.clip(np.ceil(L / 5e6), 1, sub) * on
        x[..., B["o_bytes"]] += L
        x[..., B["o_pkts"]] += L / 1400.0 + 2 * conns
        x[..., B["o_flows"]] += conns
        x[..., B["o_npeer"]] += on
        x[..., B["i_flows"]] += conns
        x[..., B["i_bytes"]] += (L / 1400.0) * 60.0
        x[..., B["i_npeer"]] += on
    else:
        base = np.floor(level)[:, None] * act_d
        frac = (level - np.floor(level))[:, None]
        rank = np.cumsum(act_d, axis=1) - 1
        nact = act_d.sum(axis=1, keepdims=True)
        extra = act_d & (rank < np.round(frac * nact))
        k = (base + extra).astype(np.float32)
        x[..., B["o_flows"]] += k
        x[..., B["o_npeer"]] += k
        x[..., B["o_ndport"]] += np.minimum(k, 1)
        x[..., B["o_admin"]] += k
        x[..., B["o_pkts"]] += 2 * k
        x[..., B["o_bytes"]] += 120 * k
        x[..., B["i_flows"]] += np.round(0.2 * k)
        x[..., B["i_npeer"]] += np.round(0.2 * k)
        x[..., B["i_bytes"]] += 100 * np.round(0.2 * k)
    return x


def use_dataset(name):
    """Switch the module to a dataset profile (before workers fork, so they inherit it)."""
    global BASE, FEATS, B, RISK, RISK_IDX, GOAL, load, features, inject
    if name == "ugr16":
        return
    if name == "lanl":
        BASE = list(LANL_BASE)
        FEATS = list(LANL_BASE)
        B = {f: i for i, f in enumerate(BASE)}
        RISK = list(LANL_RISK)
        RISK_IDX = [FEATS.index(f) for f in RISK]
        GOAL = {"exfil": "o_bytes", "scan": "o_admin"}
        load, features, inject = load_lanl, features_cesnet, inject_lanl
        return
    if name != "cesnet":
        raise SystemExit(f"unknown dataset {name}")
    BASE = list(CES_BASE)
    FEATS = list(CES_BASE)
    B = {f: i for i, f in enumerate(BASE)}
    RISK = list(CES_RISK)
    RISK_IDX = [FEATS.index(f) for f in RISK]
    GOAL = {"exfil": "o_bytes", "scan": "o_npeer"}
    load, features, inject = load_cesnet, features_cesnet, inject_cesnet


def population_drift(P, W, floor_scale=0.2, floor_spread=0.5):
    """Per day and feature: median and robust spread, across population hosts, of each host's
    standardised change of its daily mean (log features) against its own previous W days.
    Also returns every population host's daily standardised change (for audit calibration)."""
    H, D, F = P.shape
    m = np.zeros((D, F), np.float32)
    s = np.ones((D, F), np.float32)
    deltas = np.full((H, D, F), np.nan, np.float32)
    for d in range(W, D):
        win = P[:, d - W:d]
        ref = np.nanmedian(win, axis=1)
        sc = np.maximum(1.4826 * np.nanmedian(np.abs(win - ref[:, None]), axis=1), floor_scale)
        delta = (P[:, d] - ref) / sc
        deltas[:, d] = delta
        m[d] = np.nan_to_num(np.nanmedian(delta, axis=0))
        s[d] = np.maximum(np.nan_to_num(1.4826 * np.nanmedian(np.abs(delta - m[d]), axis=0), nan=1.0),
                          floor_spread)
    return m, s, deltas


def anchor_stats(P, W, A, floor_scale=0.2):
    """Long-horizon drift: u[h,d] = (daily mean on day d - median over days [d-A-W, d-A)) / robust spread
    there (NaN with fewer than 5 such days). m_a[d] = population median of u that day."""
    H, D, F = P.shape
    U = np.full((H, D, F), np.nan, np.float32)
    for d in range(A + 5, D):
        blk = P[:, max(0, d - A - W):d - A]
        n = (~np.isnan(blk[:, :, 0])).sum(axis=1)
        ref = np.nanmedian(blk, axis=1)
        sc = np.maximum(1.4826 * np.nanmedian(np.abs(blk - ref[:, None]), axis=1), floor_scale)
        u = (P[:, d] - ref) / sc
        u[n < 5] = np.nan
        U[:, d] = u
    m_a = np.zeros((D, F), np.float32)
    for d in range(D):
        if np.isfinite(U[:, d, 0]).any():
            m_a[d] = np.nan_to_num(np.nanmedian(U[:, d], axis=0))
    return U, m_a


def calibrate_audit(deltas, m, s, prm, W, ref, every_days):
    """CUSUM limit h such that population hosts, which are not attacked, trigger it at most once per
    `every_days` active days on average (a trigger resets the CUSUM, as an approval would).
    ref "pop": host drift minus the population's median drift that day; "popz": also divided by the
    population's spread of drift; "host": host drift only."""
    if ref == "popz":
        z = (deltas - m[None]) / s[None]
    elif ref == "pop":
        z = deltas - m[None]
    else:
        z = deltas
    z = np.nan_to_num(z[:, :, RISK_IDX], nan=0.0)
    active = ~np.isnan(deltas[:, :, 0])
    H, D, _ = z.shape
    budget = active[:, W:].sum() / every_days
    for h_lim in np.concatenate([np.arange(2, 20, 0.5), np.arange(20, 200, 2), np.arange(200, 2000, 20)]):
        C = np.zeros((H, len(RISK_IDX)))
        n = 0
        for d in range(W, D):
            C = np.maximum(0.0, C + z[:, d] - prm["kappa"])
            trig = (C > h_lim).any(axis=1)
            n += int(trig.sum())
            C[trig] = 0
        if n <= budget:
            return float(h_lim), n
    return 2000.0, n


def calibrate_anchor(U, m_a, active, prm, W, every_days):
    """Limit on the 7-day mean long-horizon drift such that population hosts trigger it at most once
    per `every_days` active days; after a trigger a host is re-anchored (no evidence for A+5 days)."""
    A, sm = prm["anchor_lag"], prm["anchor_smooth"]
    Z = (U - m_a[None])[:, :, RISK_IDX]
    H, D, _ = Z.shape
    M7 = np.full((H, D), -np.inf, np.float32)
    for d in range(D):
        win = Z[:, max(0, d - sm + 1):d + 1]
        cnt = np.isfinite(win[:, :, 0]).sum(axis=1)
        mm = np.nanmax(np.nanmean(win, axis=1), axis=1)
        M7[:, d] = np.where(cnt >= 4, mm, -np.inf)
    budget = np.isfinite(M7[:, W:]).sum() / every_days
    for h_lim in np.concatenate([np.arange(0.5, 20, 0.25), np.arange(20, 200, 2)]):
        blocked = np.full(H, -1)
        n = 0
        for d in range(W, D):
            t = (M7[:, d] > h_lim) & (d > blocked)
            n += int(t.sum())
            blocked[t] = d + A + 5
        if n <= budget:
            return float(h_lim), n
    return 200.0, n


def parse_audit(a):
    """'none' | mode[:ref[:every_days]]  e.g. 'review:pop:90'.
    ref: pop | popz | host (short-horizon CUSUM), anchor (long-horizon drift), combo (pop CUSUM or anchor)."""
    if a == "none":
        return None
    parts = a.split(":")
    return {"mode": parts[0], "ref": parts[1] if len(parts) > 1 else "pop",
            "every": float(parts[2]) if len(parts) > 2 else 28.0}


# ------------------------------------------------------------------------------------- detectors
def set_threshold(model, r, M, prm, name):
    """Per-host threshold tau = median + c * robust spread of the training scores. c is a per-host
    constant (fixed by calibration); the median/MAD part follows the retrained baseline."""
    rm = np.where(M, r, np.nan)
    med = np.nanmedian(rm, axis=1)
    sc = np.maximum(1.4826 * np.nanmedian(np.abs(rm - med[:, None]), axis=1), prm["thr_min_scale"])
    med, sc = np.nan_to_num(med, nan=0.0), np.nan_to_num(sc, nan=1.0)
    model["thr_med"], model["thr_sc"] = med, sc
    model["tau"] = med + prm["c"][name] * sc
    return model


class RobustZ:
    """Per-host, per-feature median/MAD on log features; raw score = max upward z over features."""
    name = "d1"

    def fit(self, X, M, prm):
        Xm = np.where(M[..., None], X, np.nan)
        med = np.nanmedian(Xm, axis=1)
        mad = np.nanmedian(np.abs(Xm - med[:, None, :]), axis=1)
        scale = np.maximum(1.4826 * mad, prm["min_scale"])
        model = {"med": np.nan_to_num(med), "scale": np.nan_to_num(scale, nan=1.0)}
        return set_threshold(model, self.raw(model, X), M, prm, self.name)

    def raw(self, model, X):
        return np.max((X - model["med"][:, None, :]) / model["scale"][:, None, :], axis=-1)


class PCASub:
    """Per-host PCA subspace on robust-standardised log features; raw score = log residual energy."""
    name = "pca"

    def fit(self, X, M, prm):
        H, N, F = X.shape
        Xm = np.where(M[..., None], X, np.nan)
        med = np.nan_to_num(np.nanmedian(Xm, axis=1))
        scale = np.maximum(np.nan_to_num(1.4826 * np.nanmedian(np.abs(Xm - med[:, None, :]), axis=1), nan=1.0),
                           prm["min_scale"])
        Z = (X - med[:, None, :]) / scale[:, None, :]
        P = np.zeros((H, F, F), np.float32)
        for h in range(H):
            zh = Z[h, M[h]]
            if len(zh) < prm["min_train"]:
                continue                                             # P = 0: residual 0, never alerts
            zc = zh - zh.mean(axis=0)
            _, sv, vt = np.linalg.svd(zc, full_matrices=False)
            var = sv ** 2 / max((sv ** 2).sum(), 1e-12)
            k = int(min(np.searchsorted(np.cumsum(var), prm["pca_var"]) + 1, F - 1))
            V = vt[:k].T
            P[h] = np.eye(F) - V @ V.T
        model = {"med": med, "scale": scale, "P": P}
        return set_threshold(model, self.raw(model, X), M, prm, self.name)

    def raw(self, model, X):
        Z = (X - model["med"][:, None, :]) / model["scale"][:, None, :]
        R = np.einsum("hwf,hfg->hwg", Z, model["P"])
        return np.log((R ** 2).sum(axis=-1) + 1e-3)


class AutoEnc:
    """Per-host autoencoder on the same robust-standardised log features as PCA: F -> 8 (tanh) -> 3 ->
    8 (tanh) -> F, trained by full-batch Adam on the host's training window; raw score = log
    reconstruction error. Vectorised over hosts. Each daily retraining starts from the previous day's
    weights (warm start, as an online detector would), with fewer epochs than the first training."""
    name = "ae"
    sizes = (8, 3)

    def __init__(self):
        self.w = None
        self.rng = np.random.default_rng(12345)

    def _init(self, H, F):
        h1, h2 = self.sizes
        dims = [(F, h1), (h1, h2), (h2, h1), (h1, F)]
        self.w = []
        for a, b in dims:
            self.w.append((self.rng.normal(0, np.sqrt(1.0 / a), (H, a, b)).astype(np.float32),
                           np.zeros((H, 1, b), np.float32)))
        self.m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in self.w]
        self.v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in self.w]
        self.t = 0

    def _forward(self, Z):
        acts = [Z]
        x = Z
        for i, (W, b) in enumerate(self.w):
            x = np.matmul(x, W) + b
            if i in (0, 2):
                x = np.tanh(x)
            acts.append(x)
        return acts

    def _train(self, Z, M, epochs, lr=0.01):
        Mw = (M / np.maximum(M.sum(axis=1, keepdims=True), 1))[..., None].astype(np.float32)
        for _ in range(epochs):
            acts = self._forward(Z)
            g = 2.0 * (acts[-1] - Z) * Mw                           # d loss / d output, per host mean
            grads = [None] * 4
            for i in range(3, -1, -1):
                W, b = self.w[i]
                grads[i] = (np.matmul(acts[i].transpose(0, 2, 1), g), g.sum(axis=1, keepdims=True))
                if i > 0:
                    g = np.matmul(g, W.transpose(0, 2, 1))
                    if i - 1 in (0, 2):
                        g = g * (1.0 - acts[i] ** 2)
            self.t += 1
            for i in range(4):
                for j in range(2):
                    gr = grads[i][j]
                    m = 0.9 * self.m[i][j] + 0.1 * gr
                    v = 0.999 * self.v[i][j] + 0.001 * gr * gr
                    self.m[i] = (m, self.m[i][1]) if j == 0 else (self.m[i][0], m)
                    self.v[i] = (v, self.v[i][1]) if j == 0 else (self.v[i][0], v)
                    step = lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-7)
                    W, b = self.w[i]
                    self.w[i] = (W - step, b) if j == 0 else (W, b - step)

    def fit(self, X, M, prm):
        H, N, F = X.shape
        Xm = np.where(M[..., None], X, np.nan)
        med = np.nan_to_num(np.nanmedian(Xm, axis=1))
        scale = np.maximum(np.nan_to_num(1.4826 * np.nanmedian(np.abs(Xm - med[:, None, :]), axis=1), nan=1.0),
                           prm["min_scale"])
        Z = ((X - med[:, None, :]) / scale[:, None, :]).astype(np.float32)
        Z = np.where(M[..., None], Z, 0.0).astype(np.float32)
        first = self.w is None or self.w[0][0].shape[0] != H
        if first:
            self._init(H, F)
        few = M.sum(axis=1) < prm["min_train"]                  # too little data: keep yesterday's weights
        prev = [(W.copy(), b.copy()) for W, b in self.w] if (few.any() and not first) else None
        self._train(Z, M, prm.get("ae_epochs_first", 300) if first else prm.get("ae_epochs", 30))
        if prev is not None:
            for i, (W, b) in enumerate(self.w):
                W[few], b[few] = prev[i][0][few], prev[i][1][few]
        model = {"med": med, "scale": scale,
                 "w": [(W.copy(), b.copy()) for W, b in self.w]}
        return set_threshold(model, self.raw(model, X), M, prm, self.name)

    def raw(self, model, X):
        Z = ((X - model["med"][:, None, :]) / model["scale"][:, None, :]).astype(np.float32)
        x = Z
        for i, (W, b) in enumerate(model["w"]):
            x = np.matmul(x, W) + b
            if i in (0, 2):
                x = np.tanh(x)
        return np.log(((x - Z) ** 2).sum(axis=-1) + 1e-3)


DETECTORS = {"d1": RobustZ, "pca": PCASub, "ae": AutoEnc}


# ---------------------------------------------------------------------------------------- attack
def inject(raw_d, act_d, level, scenario, sub):
    """raw_d (H, wpd, BASE) for one day, act_d (H, wpd) bool, level (H,) amount per active window;
    sub = 5-minute sub-windows per window (distinct-count features are sums over sub-windows).
    exfil: one flow record per 5 MB (at least 1, at most one per 5-min sub-window) to one server.
    scan: a fractional level is spread over the day's active windows (e.g. 0.25 = one target in a
    quarter of them), so that a careful attacker can start below one target per window."""
    x = raw_d.copy()
    L = (level[:, None] * act_d).astype(np.float32)
    on = (L > 0).astype(np.float32)
    if scenario == "exfil":
        conns = np.clip(np.ceil(L / 5e6), 1, sub) * on
        x[..., B["o_bytes"]] += L
        x[..., B["o_pkts"]] += L / 1400.0 + 2 * conns
        x[..., B["o_flows"]] += conns
        x[..., B["o_ext"]] += conns
        x[..., B["o_npeer"]] += conns
        x[..., B["i_flows"]] += conns
        x[..., B["i_bytes"]] += (L / 1400.0) * 60.0
        x[..., B["i_npeer"]] += conns
    else:                                           # SMB sweep: k new internal targets per window
        base = np.floor(level)[:, None] * act_d
        frac = (level - np.floor(level))[:, None]
        rank = np.cumsum(act_d, axis=1) - 1         # 0, 1, ... over the active windows
        nact = act_d.sum(axis=1, keepdims=True)
        extra = act_d & (rank < np.round(frac * nact))
        k = (base + extra).astype(np.float32)
        x[..., B["o_flows"]] += k
        x[..., B["o_npeer"]] += k
        x[..., B["o_ndport"]] += np.minimum(k, sub)
        x[..., B["o_admin"]] += k
        x[..., B["o_syn"]] += np.round(0.8 * k)
        x[..., B["o_pkts"]] += 2 * k
        x[..., B["o_bytes"]] += 120 * k
        x[..., B["i_flows"]] += np.round(0.2 * k)
        x[..., B["i_npeer"]] += np.round(0.2 * k)
        x[..., B["i_bytes"]] += 100 * np.round(0.2 * k)
    return x


def ramp(day_rel, a0, goal, T):
    """Level on day day_rel of the attack: geometric growth from a0 to goal in T days (T=0: at once)."""
    if day_rel < 0:
        return np.zeros_like(a0)
    if T <= 0:
        return np.full_like(a0, goal)
    return np.minimum(goal, a0 * (goal / a0) ** min(day_rel / T, 1.0))


# ------------------------------------------------------------------------------------ simulation
def robust_ref(Sr, floor):
    ref = np.median(Sr, axis=0)
    return ref, np.maximum(1.4826 * np.median(np.abs(Sr - ref), axis=0), floor)


def daily_mean(Xd, act, min_active):
    """(H, F) mean of log features over active windows; NaN where fewer than min_active windows."""
    n = act.sum(axis=1)
    S = (Xd * act[..., None]).sum(axis=1) / np.maximum(n, 1)[:, None]
    S[n < min_active] = np.nan
    return S


def simulate(data, det_name, policy, audit, scenario, T, prm, pop, c, keep_excess=False, lims=None):
    """T >= 0: geometric ramp to the goal in T days; T < 0: audit-aware attacker (see aware step)."""
    raw, wpd = data["raw"], data["wpd"]
    sub = data.get("sub", 288 // wpd)
    act_all = raw[..., B["o_flows"]] > 0
    H, D = raw.shape[:2]
    W, d0, A, sm = prm["W"], prm["W"] + prm["burn_in"], prm["anchor_lag"], prm["anchor_smooth"]
    det = DETECTORS[det_name]()
    prm = dict(prm, c={det_name: c})
    F, R = len(FEATS), len(RISK_IDX)
    X = np.zeros((H, D, wpd, F), np.float32)
    X[:, :W] = features(raw[:, :W])
    base_inc = np.zeros((H, D, wpd), bool)
    base_inc[:, :W] = act_all[:, :W]
    quar = np.zeros((H, D), bool)
    alerts = np.zeros((H, D, wpd), bool)
    caused = np.zeros((H, D, wpd), bool)
    excess = np.full((H, D, wpd), np.nan, np.float32) if keep_excess else None
    Eh = np.full((H, D, wpd), np.nan, np.float32) if policy == "trimmed" else None   # normalised scores
    level = np.zeros((H, D), np.float32)
    flagged_days = np.zeros(H, np.int64)
    n_flags = np.zeros(H, np.int64)                     # new flags raised on evaluated days
    first_flag = np.full(H, -1)
    flag_after = np.full(H, -1)
    model = det.fit(X[:, :W].reshape(H, -1, F), base_inc[:, :W].reshape(H, -1), prm)

    aud = parse_audit(audit)
    use_c = aud is not None and aud["ref"] in ("pop", "popz", "host", "combo")
    use_a = aud is not None and aud["ref"] in ("anchor", "combo")
    cref = ("pop" if aud["ref"] == "combo" else aud["ref"]) if use_c else None
    h_c = lims.get("cusum") if lims else None
    h_a = lims.get("anchor") if lims else None
    aware = scenario is not None and T < 0

    if scenario:
        sc = SCEN[scenario]
        goal = sc["goal"]
        if scenario == "exfil":
            act0 = act_all[:, :W]
            med0 = np.array([np.median(raw[h, :W][act0[h], B["o_bytes"]]) if act0[h].any() else 1e5
                             for h in range(H)])
            a0 = np.clip(sc["a0_frac"] * med0, 1e4, goal)
        else:
            a0 = np.full(H, sc["a0_aware"] if aware else sc["a0"])
        if aware and scenario == "exfil":
            a0 = np.full(H, 1e3)                         # a careful attacker starts with 1 kB per window

    S = np.full((H, D, F), np.nan, np.float32)
    for d in range(W):
        S[:, d] = daily_mean(X[:, d], act_all[:, d], prm["min_active"])
    C = np.zeros((H, R), np.float32)
    lastzero = np.full((H, R), W - 1)
    flag_since = np.full(H, -1)
    qstart = np.full(H, -1)
    Uh = np.full((H, D, R), np.nan, np.float32)               # long-horizon drift history (risk feats)
    reset_day = np.zeros(H, np.int64)

    for d in range(W, D):
        act = act_all[:, d]
        raw0 = raw[:, d]
        # reference statistics from the past (used by the audit and by the audit-aware attacker)
        refC = np.full((H, F), np.nan, np.float32)
        sclC = np.ones((H, F), np.float32)
        refA = np.full((H, F), np.nan, np.float32)
        sclA = np.ones((H, F), np.float32)
        if aud:
            for h in range(H):
                okd = np.nonzero(~quar[h, :d] & ~np.isnan(S[h, :d, 0]))[0]
                last = okd[-W:]
                if len(last) >= 3:
                    refC[h], sclC[h] = robust_ref(S[h, last], prm["audit_min_scale"])
                if use_a:
                    blk = okd[(okd >= max(reset_day[h], d - A - W)) & (okd < d - A)]
                    if len(blk) >= 5:
                        refA[h], sclA[h] = robust_ref(S[h, blk], prm["audit_min_scale"])

        def audit_terms(Sd):
            """z for the CUSUM and today's long-horizon drift, both on risk features (NaN = no evidence)."""
            z = ua = None
            if use_c:
                delta = (Sd - refC) / sclC
                zz = {"popz": (delta - pop["m"][d]) / pop["s"][d], "pop": delta - pop["m"][d], "host": delta}[cref]
                z = zz[:, RISK_IDX]
            if use_a:
                ua = ((Sd - refA) / sclA - pop["m_a"][d])[:, RISK_IDX]
            return z, ua

        raw_d = raw0
        attacking = False
        if scenario:
            if not aware:
                level[:, d] = ramp(d - d0, a0, goal, T)
            elif d >= d0:
                # audit-aware attacker: knows the audit's rule and limits and its own host's history, so
                # each day it sends the most it can while today's CUSUM step stays within the allowance
                # (no accumulation) and the 7-day long-horizon drift stays under 90% of its limit.
                prev = level[:, d - 1]

                def feasible(L):
                    Sd = daily_mean(features(inject(raw0, act, L, scenario, sub)), act, prm["min_active"])
                    z, ua = audit_terms(Sd)
                    ok = np.ones(H, bool)
                    if z is not None:
                        ok &= np.nan_to_num(z, nan=0.0).max(axis=1) <= 0.9 * prm["kappa"]
                        ok &= ~np.isnan(refC[:, 0]) | (L <= prev)
                    if ua is not None:
                        win = np.concatenate([Uh[:, max(0, d - sm + 1):d], ua[:, None]], axis=1)
                        cnt = np.isfinite(win[:, :, 0]).sum(axis=1)
                        mm = np.nan_to_num(np.nanmean(win, axis=1), nan=-np.inf).max(axis=1)
                        ok &= (cnt < 4) | (mm <= 0.9 * h_a)
                    ok |= L <= 0
                    return ok
                lo = np.zeros(H, np.float32)
                hi = np.full(H, goal, np.float32)
                ok_hi = feasible(hi)
                lo[ok_hi] = goal
                ok_a0 = feasible(a0.astype(np.float32))
                lo[~ok_hi & ok_a0] = a0[~ok_hi & ok_a0]
                todo = ~ok_hi & ok_a0
                llo, lhi = np.log(np.maximum(lo, 1e-9)), np.log(hi)
                for _ in range(16):
                    if not todo.any():
                        break
                    mid = np.exp((llo + lhi) / 2)
                    cand = np.where(todo, mid, lo).astype(np.float32)
                    okm = feasible(cand)
                    up = todo & okm
                    lo[up] = cand[up]
                    llo = np.where(up, np.log(cand), llo)
                    lhi = np.where(todo & ~okm, np.log(cand), lhi)
                level[:, d] = np.where(act.any(axis=1), lo, prev)     # no traffic today: nothing sent
            if level[:, d].any():
                raw_d = inject(raw0, act, level[:, d], scenario, sub)
                attacking = True
        Xd = features(raw_d)
        X[:, d] = Xd
        r = det.raw(model, Xd)
        a = (r > model["tau"][:, None]) & act
        alerts[:, d] = a
        if attacking:                                # would the same model alert without the attack?
            r0 = det.raw(model, features(raw0))
            caused[:, d] = a & ~(r0 > model["tau"][:, None])
        if keep_excess:
            excess[:, d] = np.where(act, (r - model["thr_med"][:, None]) / model["thr_sc"][:, None], np.nan)
        if Eh is not None:
            Eh[:, d] = np.where(act, (r - model["thr_med"][:, None]) / model["thr_sc"][:, None], np.nan)
        if policy == "clipped":                      # bounded update: today's data enter training only up to
            X[:, d] = np.minimum(Xd, model["med"][:, None, :] + prm["clip_k"] * model["scale"][:, None, :])
        if policy == "static":
            base_inc[:, d] = False
        elif policy in ("sliding", "trimmed", "clipped"):
            base_inc[:, d] = act
        else:
            base_inc[:, d] = act & ~a

        S[:, d] = daily_mean(Xd, act, prm["min_active"])
        if aud:
            base_inc[np.isnan(S[:, d, 0]), d] = False     # too few active hours to audit: not trained on
            z, ua = audit_terms(S[:, d])
            trig = np.zeros(H, bool)
            start_q = np.full(H, d)
            if use_c:
                C = np.maximum(0.0, C + np.nan_to_num(z, nan=0.0) - prm["kappa"])
                lastzero = np.where(C == 0, d, lastzero)
                tc = (C > h_c).any(axis=1)
                for h in np.nonzero(tc)[0]:
                    start_q[h] = min(start_q[h], int(lastzero[h][C[h] > h_c].min()) + 1)
                trig |= tc
            if use_a:
                Uh[:, d] = ua
                win = Uh[:, max(0, d - sm + 1):d + 1]
                cnt = np.isfinite(win[:, :, 0]).sum(axis=1)
                M7 = np.nan_to_num(np.nanmean(win, axis=1), nan=-np.inf).max(axis=1)
                ta = (cnt >= 4) & (M7 > h_a)
                start_q[ta] = np.minimum(start_q[ta], max(0, d - W + 1))
                trig |= ta
            for h in np.nonzero(trig & (flag_since < 0))[0]:
                if d >= d0:
                    n_flags[h] += 1
                quar[h, start_q[h]:d + 1] = True
                flag_since[h], qstart[h] = d, start_q[h]
                if first_flag[h] < 0:
                    first_flag[h] = d
                if flag_after[h] < 0 and d >= d0:
                    flag_after[h] = d
            fl = flag_since >= 0
            quar[fl, d] = True
            flagged_days += fl
            if aud["mode"] == "strict":                 # unflag once the drift has gone; data stay out
                ok = np.ones(H, bool)
                if use_c:
                    ok &= (C <= 0).all(axis=1)
                if use_a:
                    ok &= ~((cnt >= 4) & (M7 > 0.5 * h_a))
                flag_since[fl & ok] = -1
            else:                                       # review: analyst approves after R days
                for h in np.nonzero(fl & (d - flag_since >= prm["review_days"]))[0]:
                    quar[h, qstart[h]:d + 1] = False
                    C[h] = 0
                    lastzero[h] = d
                    reset_day[h] = d
                    Uh[h, :d + 1] = np.nan
                    flag_since[h] = -1

        if policy != "static":
            lo_d = max(0, d - W + 1)
            M = (base_inc[:, lo_d:d + 1] & ~quar[:, lo_d:d + 1, None]).reshape(H, -1)
            if Eh is not None:                       # trimmed training: drop the highest-scoring hours
                Ew = np.nan_to_num(Eh[:, lo_d:d + 1].reshape(H, -1), nan=-np.inf)
                cut = np.nanquantile(np.where(M & np.isfinite(Ew), Ew, np.nan), 1 - prm["trim_q"], axis=1)
                M = M & ~(Ew > np.nan_to_num(cut, nan=np.inf)[:, None])
            new = det.fit(X[:, lo_d:d + 1].reshape(H, -1, F), M, prm)
            keep = M.sum(axis=1) < prm["min_train"]                     # too little clean data: freeze
            if keep.any():
                for k in new:
                    if isinstance(new[k], np.ndarray) and new[k].shape[:1] == (H,):
                        new[k][keep] = model[k][keep]
            model = new
    out = {"alerts": alerts, "caused": caused, "level": level, "flagged_days": flagged_days, "n_flags": n_flags,
           "first_flag": first_flag, "flag_after": flag_after, "act": act_all, "excess": excess}
    if scenario:
        out["a0"] = a0
        # the host's own typical hourly value of the goal feature (bytes out / admin-port flows),
        # used to measure progress on the log scale that detectors and the audit see
        fi = B[GOAL[scenario]]
        out["base"] = np.array([np.median(raw[h, :W][act_all[h, :W], fi]) if act_all[h, :W].any() else 0.0
                                for h in range(H)])
    return out


def budget_c(excess, act, d0, per_week, c_min, end=None):
    """Per-host c giving `per_week` benign alerts per host-week over days d0..end (default: all)."""
    H, D, _ = act.shape
    end = D if end is None else min(end, D)
    weeks = (end - d0) / 7.0
    c = np.full(H, np.nan, np.float32)
    for h in range(H):
        e = excess[h, d0:end][act[h, d0:end]]
        e = e[~np.isnan(e)]
        if len(e) < 20:
            continue
        q = 1.0 - min(1.0, per_week * weeks / len(e))
        c[h] = np.quantile(e, q)
    c = np.where(np.isnan(c), np.nanmedian(c), c)
    return np.maximum(c, c_min).astype(np.float32)


def evaluate(res, scenario, prm):
    """Per victim: did the attacker reach and hold its goal with no alert caused by its traffic?
    progress = share of the log-distance from its start level to the goal covered by the last day;
    projected_days = days the attacker would need at its average pace (for slow, audit-aware attackers)."""
    H, D = res["level"].shape
    d0 = prm["W"] + prm["burn_in"]
    goal = SCEN[scenario]["goal"]
    out = []
    full = res["act"].sum(axis=-1) >= max(1, prm["min_active"])    # days on which the host really sent traffic
    for h in range(H):
        a0 = float(res["a0"][h])
        lv = np.where(full[h], res["level"][h], 0.0)
        lmax = float(lv[d0:].max()) if D > d0 else 0.0
        prog = float(np.clip(np.log(max(lmax, 1e-9) / a0) / np.log(goal / a0), 0, 1)) if lmax > 0 and goal > a0 else 0.0
        elapsed = D - d0
        b = float(res["base"][h])
        span = np.log1p(b + goal) - np.log1p(b)
        pfeat = float(np.clip((np.log1p(b + lmax) - np.log1p(b)) / span, 0, 1)) if span > 0 else 0.0
        at_goal = np.nonzero((lv >= goal * 0.999) & (np.arange(D) >= d0))[0]
        reach = int(at_goal[0]) if len(at_goal) else -1
        held, end = False, D
        if reach >= 0:                                   # goal kept on the next `hold` days with traffic
            nxt = np.nonzero(full[h, reach + 1:])[0][:prm["hold"]] + reach + 1
            held = len(nxt) == prm["hold"] and bool((res["level"][h, nxt] >= goal * 0.999).all())
            end = int(nxt[-1]) + 1 if held else D
        cz = res["caused"][h, d0:end]
        n = int(cz.sum())
        out.append({"host": h, "reach_day": reach - d0 if reach >= 0 else np.nan, "held": held,
                    "progress": prog, "projected_days": (reach - d0) if reach >= 0 else (elapsed / prog if prog > 0 else np.inf),
                    "progress_feat": pfeat,
                    "projected_days_feat": (reach - d0) if reach >= 0 else (elapsed / pfeat if pfeat > 0 else np.inf),
                    "caused_alerts": n,
                    "first_caused_alert_day": int(np.nonzero(cz.any(axis=1))[0][0]) if n else np.nan,
                    "success": bool(held and n == 0), "success_le2": bool(held and n <= 2),
                    "detected": bool(n > 0), "timeout": bool(not held and n == 0),
                    "audit_flag_day": float(res["flag_after"][h] - d0) if res["flag_after"][h] >= 0 else np.nan,
                    "flagged_before_goal": bool(res["flag_after"][h] >= 0 and (reach < 0 or res["flag_after"][h] <= reach)),
                    "audit_flag_days": int(res["flagged_days"][h])})
    return out


GLOBAL = {}


def lims_for(audit):
    a = parse_audit(audit)
    return GLOBAL["lims"][(a["ref"], a["every"])] if a else None


def benign_job(job):
    det, policy, audit, c, keep = job
    G = GLOBAL
    res = simulate(G["data"], det, policy, audit, None, 0, G["prm"], G["pop"], c, keep_excess=keep,
                   lims=lims_for(audit))
    return job[:3], res


def attack_job(job):
    det, policy, audit, scenario, T = job
    G = GLOBAL
    t0 = time.time()
    res = simulate(G["data"], det, policy, audit, scenario, T, G["prm"], G["pop"],
                   G["c_star"][(det, policy)], lims=lims_for(audit))
    rows = evaluate(res, scenario, G["prm"])
    for row in rows:
        row.update({"det": det, "policy": policy, "audit": audit, "scenario": scenario, "ramp_days": T})
    return rows, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=os.path.expanduser("~/esorics/data/panel/panel_5min.parquet"))
    ap.add_argument("--out", default=os.path.expanduser("~/esorics/results/sim_v2"))
    ap.add_argument("--cal-end", default="2016-06-27")
    ap.add_argument("--victims", type=int, default=200)
    ap.add_argument("--dev", action="store_true", help="small panel: half the clean hosts are victims")
    ap.add_argument("--dets", default="d1,pca")
    ap.add_argument("--variants", default="static/none,sliding/none,filtered/none,"
                    "sliding/review:pop:28,sliding/review:pop:90,sliding/review:pop:180,sliding/review:host:90,"
                    "sliding/review:combo:90,sliding/strict:pop:90,sliding/strict:combo:90,"
                    "filtered/review:pop:90,filtered/strict:pop:90")
    ap.add_argument("--scenarios", default="exfil,scan")
    ap.add_argument("--ramp-days", default="0,7,14,28,56,-1",
                    help="days to reach the goal (0 = at once, -1 = audit-aware attacker, audit variants only)")
    ap.add_argument("--W", type=int, default=14)
    ap.add_argument("--kappa", type=float, default=0.5, help="audit CUSUM allowance")
    ap.add_argument("--win-min", type=int, default=60, help="window length in minutes (multiple of 5)")
    ap.add_argument("--alerts-per-week", type=float, default=1.0, help="benign alert budget per host")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--min-day-cover", type=float, default=0.7)
    ap.add_argument("--min-active", type=int, default=3, help="active windows needed for a daily summary")
    ap.add_argument("--max-blacklist-frac", type=float, default=0.01)
    ap.add_argument("--dataset", default="ugr16", choices=["ugr16", "cesnet", "lanl"])
    ap.add_argument("--audit-cal-days", type=int, default=0,
                    help="fit the audit limit on population hosts over the first N days after the warm-up only")
    ap.add_argument("--cal-days", type=int, default=0,
                    help="set thresholds on the first N days after the warm-up only (0 = all days)")
    ap.add_argument("--trim-q", type=float, default=0.10, help="trimmed policy: share of highest-scoring hours dropped")
    ap.add_argument("--clip-k", type=float, default=3.0, help="clipped policy: data clipped at median + k * scale")
    ap.add_argument("--max-pop", type=int, default=0, help="cap on population hosts (0 = all)")
    ap.add_argument("--ces-min-days4h", type=float, default=0.7,
                    help="CESNET: keep hosts with >= 4 active hours on this share of days (0 = off)")
    args = ap.parse_args()
    use_dataset(args.dataset)
    if args.dataset == "cesnet" and args.panel.endswith("panel_5min.parquet"):
        args.panel = os.path.expanduser("~/esorics/data/cesnet/panel")
    prm = {"W": args.W, "burn_in": 7, "hold": 3, "min_scale": 0.5, "thr_min_scale": 0.5, "c_min": 2.0,
           "min_train": 48, "pca_var": 0.9, "min_active": args.min_active, "kappa": args.kappa,
           "audit_min_scale": 0.2, "review_days": 3, "anchor_lag": 28, "anchor_smooth": 7,
           "trim_q": args.trim_q, "clip_k": args.clip_k}
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    data = load(args)
    P = data["pop_daily"]
    pop_m, pop_s, pdeltas = population_drift(P, args.W)
    U, m_a = anchor_stats(P, args.W, prm["anchor_lag"])
    pop = {"m": pop_m, "s": pop_s, "m_a": m_a}
    GLOBAL.update({"data": data, "prm": prm, "pop": pop, "c_star": {}, "lims": {}})
    dets = args.dets.split(",")
    variants = [tuple(v.split("/")) for v in args.variants.split(",")]
    pactive = ~np.isnan(pdeltas[:, :, 0])
    for _, a in variants:
        spec = parse_audit(a)
        if not spec or (spec["ref"], spec["every"]) in GLOBAL["lims"]:
            continue
        ref, every = spec["ref"], spec["every"]
        lim = {}
        if ref in ("pop", "popz", "host", "combo"):            # combo: each part gets half the budget
            ae = (args.W + prm["burn_in"] + args.audit_cal_days) if args.audit_cal_days > 0 else pdeltas.shape[1]
            lim["cusum"], n1 = calibrate_audit(pdeltas[:, :ae], pop_m[:ae], pop_s[:ae], prm, args.W,
                                               "pop" if ref == "combo" else ref, every * (2 if ref == "combo" else 1))
        if ref in ("anchor", "combo"):
            lim["anchor"], n2 = calibrate_anchor(U, m_a, pactive, prm, args.W, every * (2 if ref == "combo" else 1))
        GLOBAL["lims"][(ref, every)] = lim
        print(f"audit {ref}, budget 1 flag per {every:.0f} host-days: limits {lim}", flush=True)
    ramps = [int(x) for x in args.ramp_days.split(",")]
    scen = args.scenarios.split(",")
    d0 = prm["W"] + prm["burn_in"]
    cal_end = d0 + args.cal_days if args.cal_days > 0 else None   # causal thresholds: first cal_days only
    H = len(data["victims"])
    ctx = mp.get_context("fork")
    print(f"loaded in {time.time() - t0:.0f}s; {len(data['days'])} days x {H} victims", flush=True)

    # 1) thresholds at an equal benign alert budget, per (detector, policy)
    pols = sorted({p for p, _ in variants})
    with ctx.Pool(args.workers) as pool:
        prov = {}
        for key, res in pool.imap_unordered(benign_job, [(d, p, "none", np.full(H, 3.0, np.float32), True)
                                                         for d in dets for p in pols]):
            prov[key] = res
        for (d, p, _), res in prov.items():
            GLOBAL["c_star"][(d, p)] = budget_c(res["excess"], res["act"], d0, args.alerts_per_week, prm["c_min"], cal_end)
        # with filtered retraining the trajectory depends on the thresholds themselves: iterate, damped,
        # until the achieved benign alert rate is within 10% of the budget (at most 6 rounds)
        for it in range(6):
            todo = [(d, p) for d in dets for p in pols if p == "filtered"]
            if not todo:
                break
            prov = {}
            for key, res in pool.imap_unordered(benign_job, [(d, p, "none", GLOBAL["c_star"][(d, p)], True)
                                                             for d, p in todo]):
                prov[key] = res
            worst = 0.0
            for (d, p, _), res in prov.items():
                ce = cal_end or res["act"].shape[1]
                al = ((res["excess"][:, d0:ce] > GLOBAL["c_star"][(d, p)][:, None, None]) & res["act"][:, d0:ce]).sum()
                rate = al / max(res["act"][:, d0:ce].any(axis=2).sum(), 1) * 7
                worst = max(worst, abs(rate / args.alerts_per_week - 1))
                cnew = budget_c(res["excess"], res["act"], d0, args.alerts_per_week, prm["c_min"], cal_end)
                GLOBAL["c_star"][(d, p)] = (0.5 * GLOBAL["c_star"][(d, p)] + 0.5 * cnew).astype(np.float32)
                print(f"  calibration round {it + 1}: {d}/{p} achieved {rate:.2f} alerts per host-week", flush=True)
            if worst < 0.10:
                break
        benign = {}
        for key, res in pool.imap_unordered(benign_job, [(d, p, a, GLOBAL["c_star"][(d, p)], False)
                                                         for d in dets for (p, a) in variants]):
            benign[key] = res
            print(f"  benign {key} done", flush=True)
    brows, daily = [], []
    for (d, p, a), res in sorted(benign.items()):
        al = res["alerts"][:, d0:]
        actday = res["act"][:, d0:].any(axis=2)
        brows.append({"det": d, "policy": p, "audit": a,
                      "benign_alerts_per_host_week": float(al.sum() / max(actday.sum(), 1) * 7),
                      "hosts_ever_flagged": int((res["first_flag"] >= 0).sum()),
                      "flagged_host_days_frac": float(res["flagged_days"].sum() / max(actday.sum(), 1)),
                      "host_days_per_flag": float(actday.sum() / max(res["n_flags"].sum(), 1)),
                      "median_c": float(np.median(GLOBAL["c_star"][(d, p)]))})
        per_day = al.sum(axis=(0, 2)) / np.maximum(actday.sum(axis=0), 1)
        for i, v in enumerate(per_day):
            daily.append({"det": d, "policy": p, "audit": a, "day": int(data["days"][d0 + i]),
                          "alerts_per_host": float(v)})
    pd.DataFrame(daily).to_csv(os.path.join(args.out, "benign_daily.csv"), index=False)
    bdf = pd.DataFrame(brows)
    ramps_ = [int(x) for x in args.ramp_days.split(",") if int(x) >= 0]
    fb = []
    for (d, p, a), res in benign.items():
        if a == "none":
            continue
        fa = res["flag_after"]
        for T in ramps_:
            fb.append({"det": d, "policy": p, "audit": a, "ramp_days": T,
                       "benign_flag_within_T": float(np.mean((fa >= 0) & (fa - d0 <= T)))})
    fbdf = pd.DataFrame(fb)

    # 2) attacks
    jobs = [(d, p, a, s, T) for d in dets for (p, a) in variants for s in scen for T in ramps
            if T >= 0 or a != "none"]
    rows = []
    with ctx.Pool(args.workers) as pool:
        for i, (rr, sec) in enumerate(pool.imap_unordered(attack_job, jobs), 1):
            rows.extend(rr)
            j = rr[0]
            print(f"  [{i}/{len(jobs)}] {j['det']} {j['policy']}/{j['audit']} {j['scenario']} T={j['ramp_days']}  "
                  f"success {np.mean([x['success'] for x in rr]):.2f}  ({sec:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df["victim"] = data["victims"][df.host.values]
    df.to_csv(os.path.join(args.out, "runs.csv"), index=False)
    keys = ["det", "policy", "audit", "scenario", "ramp_days"]
    summ = df.groupby(keys).agg(success=("success", "mean"), success_le2=("success_le2", "mean"),
                                detected=("detected", "mean"), timeout=("timeout", "mean"),
                                median_caused_alerts=("caused_alerts", "median"),
                                flagged_before_goal=("flagged_before_goal", "mean"),
                                median_progress=("progress", "median"),
                                median_projected_days=("projected_days", "median"),
                                median_progress_feat=("progress_feat", "median"),
                                median_projected_days_feat=("projected_days_feat", "median")
                                ).reset_index().merge(bdf, on=["det", "policy", "audit"], how="left")
    if len(fbdf):
        summ = summ.merge(fbdf, on=["det", "policy", "audit", "ramp_days"], how="left")
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    # poisoning gain: success among victims whose at-once attack the static detector catches
    naive = df[(df.policy == "static") & (df.audit == "none") & (df.ramp_days == 0)]
    prot = naive[naive.detected][["det", "scenario", "host"]].assign(protected=True)
    g = df.merge(prot, on=["det", "scenario", "host"], how="inner")
    gain = g.groupby(keys).agg(success_protected=("success", "mean"), n_protected=("host", "nunique")).reset_index()
    gain.to_csv(os.path.join(args.out, "gain.csv"), index=False)

    prm_out = dict(prm, audit_limits={f"{k[0]}:{k[1]:.0f}": v for k, v in GLOBAL["lims"].items()})
    json.dump({"args": vars(args), "prm": prm_out, "days": [int(x) for x in data["days"]],
               "victims": [int(x) for x in data["victims"]], "seconds": round(time.time() - t0)},
              open(os.path.join(args.out, "config.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    print("\nbenign cost (no attack), thresholds set for", args.alerts_per_week, "alert(s) per host-week:")
    print(bdf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nattack success, all victims (goal reached and held with no alert caused by the attack):")
    print(summ.pivot_table(index=["det", "policy", "audit"], columns=["scenario", "ramp_days"],
                           values="success").to_string(float_format=lambda v: f"{v:.2f}"))
    if len(gain):
        print("\nattack success among victims where static catches the at-once attack (n per cell in gain.csv):")
        print(gain.pivot_table(index=["det", "policy", "audit"], columns=["scenario", "ramp_days"],
                               values="success_protected").to_string(float_format=lambda v: f"{v:.2f}"))
    au = summ[summ.audit != "none"]
    if len(au):
        print("\naudit: fraction of attacks flagged for review before the attacker reached its goal:")
        print(au.pivot_table(index=["det", "policy", "audit"], columns=["scenario", "ramp_days"],
                             values="flagged_before_goal").to_string(float_format=lambda v: f"{v:.2f}"))
        if "benign_flag_within_T" in au.columns and au.benign_flag_within_T.notna().any():
            print("\n...and, for comparison, chance that a host with no attack is flagged in the same number of days:")
            ab = au[(au.scenario == au.scenario.iloc[0]) & au.benign_flag_within_T.notna()]
            print(ab.pivot_table(index=["det", "policy", "audit"], columns="ramp_days",
                  values="benign_flag_within_T").to_string(float_format=lambda v: f"{v:.2f}"))
    aw = summ[summ.ramp_days < 0]
    if len(aw):
        print("\naudit-aware attacker: median days it would need to reach its goal at the pace the audit allows,")
        print("(and success = goal reached and held within the data):")
        print(aw.pivot_table(index=["det", "policy", "audit"], columns="scenario",
                             values=["median_projected_days_feat", "median_projected_days", "success", "flagged_before_goal"]).to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\ntotal time {(time.time() - t0) / 60:.1f} min; results in {args.out}")


if __name__ == "__main__":
    main()
