#!/usr/bin/env python3
"""Draw the four ESORICS paper figures (LNCS text width, 4.8 in) from the v3 simulator results.

    python3 paper_figures.py <v3 folder> [--outdir DIR]

<v3 folder> is the unpacked v3_results.tar (holds ugr_main/ and ces_main/, each with summary.csv,
gain.csv and runs.csv). Figures are written to --outdir (default: next to this script).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

W_IN = 4.8
STYLE = {
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
}
POL = [("static", "none", "Static (never retrained)", "#7f7f7f", ":", "s"),
       ("sliding", "none", "Retrained daily", "#c0450f", "-", "o"),
       ("sliding", "review:pop:90", "Retrained daily + audit, review", "#2b63a6", "--", "^"),
       ("sliding", "strict:pop:90", "Retrained daily + audit, strict", "#14325c", "-.", "D")]


def letter(ax, s):
    ax.text(-0.2, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def success_grid(gain, ramps, height=4.1):
    """2 x 2 panels (detector x attack): success among protected hosts against days to the goal."""
    xl = ["at once" if r == 0 else str(r) for r in ramps]
    fig, axs = plt.subplots(2, 2, figsize=(W_IN, height), sharex=True, sharey=True)
    for i, (det, dname) in enumerate([("d1", "Robust z"), ("pca", "PCA")]):
        for j, (sc, sname) in enumerate([("exfil", "Exfiltration"), ("scan", "Scan")]):
            ax = axs[i, j]
            g = gain[(gain.det == det) & (gain.scenario == sc)]
            n = int(g[(g.policy == "static") & (g.ramp_days == 0)].n_protected.iloc[0])
            for p, a, lab, col, ls, mk in POL:
                x = g[(g.policy == p) & (g.audit == a)].set_index("ramp_days").reindex(ramps)
                ax.plot(range(len(ramps)), x.success_protected.values, ls=ls, marker=mk, color=col, lw=1.3,
                        ms=3.5, label=lab)
            ax.set_title(f"{dname}, {sname}")
            ax.text(0.03, 0.96, f"n = {n} hosts", transform=ax.transAxes, va="top", fontsize=7, color="#555555")
            ax.set_xticks(range(len(ramps))); ax.set_xticklabels(xl); ax.set_ylim(-0.03, 1.0); ax.margins(x=0.05)
            letter(ax, "abcd"[2 * i + j])
    for ax in axs[:, 0]:
        ax.set_ylabel("Attack success")
    for ax in axs[1, :]:
        ax.set_xlabel("Days to reach the goal")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.88), h_pad=1.0, w_pad=1.6)
    return fig


def make_figures(v3):
    plt.rcParams.update(STYLE)
    v3 = Path(v3)
    ug = pd.read_csv(v3 / "ugr_main" / "gain.csv")
    us = pd.read_csv(v3 / "ugr_main" / "summary.csv")
    ur = pd.read_csv(v3 / "ugr_main" / "runs.csv")
    cg = pd.read_csv(v3 / "ces_main" / "gain.csv")
    cr = pd.read_csv(v3 / "ces_main" / "runs.csv")
    figs = {}

    # Figure 1: UGR'16 attack success among protected hosts
    figs["fig1_poisoning_success.png"] = success_grid(ug, [0, 7, 14, 28, 56])

    # Figure 2: UGR'16 flagged before the goal, attacked against not attacked
    bud = [("review:pop:28", "1 per 28", "#8db3e2"), ("review:pop:90", "1 per 90", "#2b63a6"),
           ("review:pop:180", "1 per 180", "#0d2549")]
    r2 = [7, 14, 28, 56]
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.6), sharey=True)
    for j, (sc, sname) in enumerate([("exfil", "Exfiltration"), ("scan", "SMB scan")]):
        ax = axs[j]
        for a, lab, col in bud:
            x = us[(us.det == "d1") & (us.policy == "sliding") & (us.audit == a)
                   & (us.scenario == sc)].set_index("ramp_days").reindex(r2)
            ax.plot(range(4), x.flagged_before_goal.values, "-o", color=col, lw=1.3, ms=3.5)
            ax.plot(range(4), x.benign_flag_within_T.values, "--o", color=col, lw=1.1, ms=3.5, mfc="white")
        ax.set_title(f"{sname} (200 hosts)"); ax.set_xticks(range(4)); ax.set_xticklabels([str(r) for r in r2])
        ax.set_ylim(-0.03, 1.03); ax.set_xlabel("Days to reach the goal"); ax.margins(x=0.06)
        letter(ax, "ab"[j])
    axs[0].set_ylabel("Hosts flagged")
    hl = [Line2D([], [], color=c, lw=1.3, marker="o", ms=3.5) for _, _, c in bud]
    hs = [Line2D([], [], color="k", lw=1.3), Line2D([], [], color="k", lw=1.1, ls="--", marker="o", ms=3.5, mfc="white")]
    fig.legend(hl + hs, [f"Budget {b[1]}" for b in bud] + ["Attacked", "Not attacked"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=1.6)
    figs["fig2_audit_flags.png"] = fig

    # Figure 3: days the audit-aware attacker would need, both networks
    xs = np.logspace(0.5, 4.3, 400)
    cur = [("exfil", "review:pop:90", "Exfiltration, review", "#1b7f79", "-"),
           ("exfil", "strict:pop:90", "Exfiltration, strict", "#1b7f79", "--"),
           ("scan", "review:pop:90", "Scan, review", "#6a3d9a", "-"),
           ("scan", "strict:pop:90", "Scan, strict", "#6a3d9a", "--")]
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.6), sharey=True)
    for j, (runs, name, span) in enumerate([(ur, "UGR'16", 73), (cr, "CESNET", 259)]):
        ax = axs[j]
        for sc, a, lab, col, ls in cur:
            d = runs[(runs.det == "d1") & (runs.policy == "sliding") & (runs.audit == a)
                     & (runs.scenario == sc) & (runs.ramp_days < 0)].projected_days_feat.values
            ax.plot(xs, [(d <= x).mean() for x in xs], color=col, ls=ls, lw=1.4, label=lab)
        ax.axvline(span, color="#8a8a8a", lw=0.9, zorder=0)          # last day of data
        ax.axvline(365, color="#8a8a8a", lw=0.9, ls=":", zorder=0)   # one year
        ax.set_xscale("log"); ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(0, 1.04)
        ax.set_xticks([10, 100, 1000, 10000]); ax.set_xticklabels(["10", "100", "1k", "10k"])
        ax.set_title(name); ax.set_xlabel("Days needed")
        letter(ax, "ab"[j])
    axs[0].set_ylabel("Share of hosts")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.82), w_pad=1.4)
    figs["fig3_aware_pace.png"] = fig

    # Figure 4: CESNET attack success among protected hosts
    figs["fig4_cesnet_success.png"] = success_grid(cg, [0, 7, 14, 28, 56, 112])
    return figs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v3")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    out = Path(args.outdir)
    for name, fig in make_figures(args.v3).items():
        fig.savefig(out / name)
        plt.close(fig)
    print("figures written to", out)


if __name__ == "__main__":
    main()
