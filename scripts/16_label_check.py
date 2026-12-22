#!/usr/bin/env python3
"""ESORICS 2027 - step 16: do the paper's detectors see UGR'16's real labelled traffic?

Uses the same per-host hourly features, detectors (robust z, PCA) and thresholds as 08_sim.py on the
656 persistently active hosts of the panel, over all 23 weeks:
  * thresholds are fitted only on calibration days (before 27 June 2016), on hours without any label,
    for one alert per host-week (as in the paper);
  * the test period (late July - August 2016) is then scored, and every labelled host-hour is checked.
Policies: "sliding" (retrained daily on the last 14 days with data, as deployed) and "frozen" (trained
on calibration days -28..-15, thresholds set on days -14..-1, then never retrained).

For each label kind and direction (o = host is the source, i = host is the destination) it reports
hosts and host-hours with that label, the share of those hours that raise an alert (recall), the share
of hosts with at least one alerted labelled hour, the alert rate on unlabelled hours, the lift over
alerting at random at that rate, and the AUC of the score margin (labelled vs unlabelled hours).
Also the recall at one alert per host-week on the unlabelled test hours themselves (hindsight
threshold), which compares detectors and policies at equal cost. Strata: all labelled hours; "new" = the host had no flow with that label before the test period;
"dominant" = at least half of the hour's flows in that direction carry the label.

    python3 16_label_check.py --out ~/esorics/results/labels
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sim", os.path.join(HERE, "08_sim.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
BASE, FEATS = sim.BASE, sim.FEATS
LABS = ["anomaly-spam", "anomaly-sshscan", "anomaly-udpscan", "blacklist", "dos", "nerisbotnet",
        "scan11", "scan44"]


def load(path, cal_end, min_cover):
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    labcols = [f"{s}_lab_{L}" for s in "oi" for L in LABS if f"{s}_lab_{L}" in names]
    cols = ["host", "win_start", "o_flows", "o_bytes", "o_pkts", "o_npeer", "o_ndport", "o_ext", "o_syn",
            "o_rst", "o_dp_22", "o_dp_23", "o_dp_445", "o_dp_3389", "o_dp_25", "o_udp", "i_flows",
            "i_bytes", "i_npeer"]
    wins, hosts = set(), set()
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["host", "win_start"]).to_pandas()
        wins.update(t.win_start.unique().tolist())
        hosts.update(t.host.unique().tolist())
    w = np.array(sorted(wins))
    cover = pd.Series(w // 86400).value_counts()
    days = np.array(sorted(cover[cover >= min_cover * 288].index))
    dpos = pd.Series(np.arange(len(days)), index=days)
    hosts = np.array(sorted(hosts))
    hpos = pd.Series(np.arange(len(hosts)), index=hosts)
    H, D = len(hosts), len(days)
    raw = np.zeros((H, D, 24, len(BASE)), np.float32)
    lab = np.zeros((H, D, 24, len(labcols)), np.float32)
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols + labcols).to_pandas()
        t["day"] = t.win_start // 86400
        t = t[t.day.isin(dpos.index)]
        if not len(t):
            continue
        t["o_admin"] = t[["o_dp_22", "o_dp_23", "o_dp_445", "o_dp_3389"]].sum(axis=1)
        ix = (hpos.loc[t.host.values].values, dpos.loc[t.day.values].values,
              ((t.win_start % 86400) // 3600).values)
        np.add.at(raw, ix, t[BASE].values.astype(np.float32))
        np.add.at(lab, ix, t[labcols].values.astype(np.float32))
        del t
    n_cal = int((days < int(pd.Timestamp(cal_end).timestamp()) // 86400).sum())
    return raw, lab, labcols, days, hosts, n_cal


def budget(excess, ok, per_week, c_min):
    """Per-host c for `per_week` alerts per host-week over the hours in `ok` (H, D, 24)."""
    H = excess.shape[0]
    c = np.full(H, np.nan, np.float32)
    days_act = ok.any(axis=2).sum(axis=1)
    for h in range(H):
        e = excess[h][ok[h]]
        if len(e) < 20:
            continue
        q = 1.0 - min(1.0, per_week * days_act[h] / 7.0 / len(e))
        c[h] = np.quantile(e, q)
    c = np.where(np.isnan(c), np.nanmedian(c), c)
    return np.maximum(c, c_min).astype(np.float32)


def fit(det, X, M, prm, prev=None):
    H, F = X.shape[0], X.shape[-1]
    model = det.fit(X.reshape(H, -1, F), M.reshape(H, -1), prm)
    keep = M.reshape(H, -1).sum(axis=1) < prm["min_train"]
    if prev is not None and keep.any():
        for k in model:
            if isinstance(model[k], np.ndarray) and model[k].shape[:1] == (H,):
                model[k][keep] = prev[k][keep]
    return model


def excess_of(det, model, Xd):
    r = det.raw(model, Xd)
    return (r - model["thr_med"][:, None]) / model["thr_sc"][:, None]


def auc(pos, neg, rng, cap=2_000_000):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    if len(neg) > cap:
        neg = rng.choice(neg, cap, replace=False)
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=os.path.expanduser("~/esorics/data/panel/panel_5min.parquet"))
    ap.add_argument("--out", default=os.path.expanduser("~/esorics/results/labels"))
    ap.add_argument("--cal-end", default="2016-06-27")
    ap.add_argument("--W", type=int, default=14)
    ap.add_argument("--alerts-per-week", type=float, default=1.0)
    ap.add_argument("--min-day-cover", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    prm = {"W": args.W, "burn_in": 7, "min_scale": 0.5, "thr_min_scale": 0.5, "c_min": 2.0,
           "min_train": 48, "pca_var": 0.9, "c": {"d1": 0.0, "pca": 0.0}}
    raw, lab, labcols, days, hosts, n_cal = load(args.panel, args.cal_end, args.min_day_cover)
    H, D = raw.shape[:2]
    act = raw[..., BASE.index("o_flows")] > 0
    X = sim.features(raw)
    anylab = lab.sum(axis=-1) > 0
    clean = act & ~anylab
    W, d0 = args.W, args.W + prm["burn_in"]
    test = np.zeros(D, bool)
    test[n_cal:] = True
    print(f"hosts {H}  days {D} (calibration {n_cal}, test {D - n_cal})  loaded in {time.time() - t0:.0f}s",
          flush=True)

    # labels present, by kind and direction, in calibration and test
    rows = []
    for j, col in enumerate(labcols):
        L = lab[..., j] > 0
        for name, sel in (("calibration", ~test), ("test", test)):
            m = L[:, sel] & act[:, sel]
            rows.append({"label": col, "period": name, "hosts": int(m.any(axis=(1, 2)).sum()),
                         "host_hours": int(m.sum()), "flows": float(lab[:, sel, :, j].sum())})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "label_counts.csv"), index=False)
    print(pd.DataFrame(rows).pivot_table(index="label", columns="period", values=["hosts", "host_hours"]).to_string(),
          flush=True)

    rng = np.random.default_rng(args.seed)
    out = []
    for det_name in ("d1", "pca"):
        det = sim.DETECTORS[det_name]()
        # sliding: score day d with the model trained on the W days before it, then retrain
        ex_s = np.full((H, D, 24), np.nan, np.float32)
        model = fit(det, X[:, :W], act[:, :W], prm)
        for d in range(W, D):
            ex_s[:, d] = np.where(act[:, d], excess_of(det, model, X[:, d]), np.nan)
            model = fit(det, X[:, d - W + 1:d + 1], act[:, d - W + 1:d + 1], prm, model)
        cal_ok = clean.copy()
        cal_ok[:, :d0] = False
        cal_ok[:, n_cal:] = False
        c_s = budget(np.nan_to_num(ex_s, nan=-np.inf), cal_ok & ~np.isnan(ex_s), args.alerts_per_week, prm["c_min"])
        # frozen: trained on calibration days -28..-15, thresholds on -14..-1, never retrained
        a, b = n_cal - 2 * W, n_cal - W
        fm = fit(det, X[:, a:b], act[:, a:b], prm)
        ex_f = np.full((H, D, 24), np.nan, np.float32)
        for d in range(b, D):
            ex_f[:, d] = np.where(act[:, d], excess_of(det, fm, X[:, d]), np.nan)
        fz_ok = clean.copy()
        fz_ok[:, :b] = False
        fz_ok[:, n_cal:] = False
        c_f = budget(np.nan_to_num(ex_f, nan=-np.inf), fz_ok & ~np.isnan(ex_f), args.alerts_per_week, prm["c_min"])
        print(f"{det_name}: scored in {time.time() - t0:.0f}s", flush=True)

        for pol, ex, c in (("sliding", ex_s, c_s), ("frozen", ex_f, c_f)):
            margin = ex - c[:, None, None]
            alert = (margin > 0) & act
            tc = clean & test[None, :, None] & ~np.isnan(ex)
            # hindsight comparison at equal cost: per-host threshold giving one alert per host-week on
            # the unlabelled test hours themselves
            c_t = budget(np.nan_to_num(ex, nan=-np.inf), tc, args.alerts_per_week, -np.inf)
            alert_t = (ex > c_t[:, None, None]) & act
            tdays = (act & test[None, :, None]).any(axis=2).sum()
            cal_days = (cal_ok if pol == "sliding" else fz_ok).any(axis=2).sum()
            cal_rate = float(alert[(cal_ok if pol == "sliding" else fz_ok)].sum() / max(cal_days, 1) * 7)
            clean_rate = float(alert[tc].sum() / max(tdays, 1) * 7)
            clean_frac = float(alert[tc].mean())
            neg = margin[tc]
            groups = [(f"{s}_any", None, s) for s in "oi"] + [(col, j, col[0]) for j, col in enumerate(labcols)]
            for gname, j, side in groups:
                if j is None:
                    js = [k for k, cl in enumerate(labcols) if cl[0] == side]
                    L = lab[..., js].sum(axis=-1)
                else:
                    js = [j]
                    L = lab[..., j]
                base = act & test[None, :, None] & (L > 0) & ~np.isnan(ex)
                before = (lab[:, :n_cal][..., js].sum(axis=(1, 2, 3)) == 0)
                flows = raw[..., BASE.index("o_flows" if side == "o" else "i_flows")]
                strata = {"all": base, "new": base & before[:, None, None],
                          "dominant": base & (L >= 0.5 * np.maximum(flows, 1))}
                for sname, m in strata.items():
                    nh = int(m.sum())
                    hosts_m = m.any(axis=(1, 2))
                    rec = float(alert[m].mean()) if nh else np.nan
                    out.append({"det": det_name, "policy": pol, "label": gname, "stratum": sname,
                                "hosts": int(hosts_m.sum()), "host_hours": nh, "recall": rec,
                                "host_recall": float((alert & m).any(axis=(1, 2))[hosts_m].mean()) if nh else np.nan,
                                "recall_at_test_budget": float(alert_t[m].mean()) if nh else np.nan,
                                "auc": auc(margin[m], neg, rng) if nh else np.nan,
                                "clean_alert_frac": clean_frac,
                                "lift": rec / clean_frac if nh and clean_frac > 0 else np.nan,
                                "clean_alerts_per_host_week_test": clean_rate,
                                "alerts_per_host_week_calibration": cal_rate})
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(args.out, "label_check.csv"), index=False)
    json.dump({"args": vars(args), "prm": {k: v for k, v in prm.items() if k != "c"}, "hosts": int(H),
               "days": [int(x) for x in days], "n_cal_days": n_cal, "labels": labcols},
              open(os.path.join(args.out, "config.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    show = res[res.stratum.isin(["all", "new", "dominant"]) & (res.host_hours > 0)]
    print("\nrecall = share of labelled host-hours that raise an alert; lift = recall / alert share of unlabelled hours")
    print(show.pivot_table(index=["label", "stratum"], columns=["det", "policy"], values="recall").round(3).to_string())
    print("\nrecall at one alert per host-week on the unlabelled test hours (hindsight, equal cost)")
    print(show.pivot_table(index=["label", "stratum"], columns=["det", "policy"], values="recall_at_test_budget").round(3).to_string())
    print("\nAUC of the score margin, labelled vs unlabelled test hours")
    print(show.pivot_table(index=["label", "stratum"], columns=["det", "policy"], values="auc").round(3).to_string())
    print("\nhosts / host-hours per row (det d1, sliding)")
    print(show[(show.det == "d1") & (show.policy == "sliding")][["label", "stratum", "hosts", "host_hours"]].to_string(index=False))
    print("\nalerts per host-week on unlabelled hours: calibration vs test")
    print(res.groupby(["det", "policy"])[["alerts_per_host_week_calibration", "clean_alerts_per_host_week_test"]].first().round(2).to_string())
    print(f"\ntotal time {(time.time() - t0) / 60:.1f} min; results in {args.out}", flush=True)


if __name__ == "__main__":
    main()
