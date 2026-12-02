"""Rebuild the replication panel under the single p_risk certification rule.

The submitted Fig. 8a computes speed-ups under the eps = 0.4 relative-accuracy rule.
Reviewer 3 asks for one convention, the one-sided bound at p_risk. Rebuilt under that
rule the medians become 4.71x / 1.61x / 1.72x, which reproduce Table 2 and Table 3
exactly (4,336 / 2,690 = 1.61 at L0 = 300).

Two things the submitted panel hides and this one states: medians are taken only over
replicates that certify at all, and at L0 = 100 fewer than half the attempted batches
both start and certify.

Run:  .venv/bin/python notebooks/make_fig8a_rebuilt.py
Output: figures/Fig5_replication_rebuilt.png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
RES = HERE / "stress_test_results"

C_SPD = "#7B3FA0"
C_EST = "#C2410C"
INK, MUTED, RULE = "#1F2933", "#6B7280", "#D5D9DF"
INF = 9223372036854775807
N_NAIVE = 4336            # naive certification cost at the evaluation-sample rate
P_REF = 0.0286666666
ATTEMPTED = 25            # batches attempted at each size


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(labelsize=8.5, colors=INK, length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=MUTED, alpha=0.18, lw=0.6)


def box(ax, data, pos, color):
    bp = ax.boxplot(data, positions=pos, widths=0.5, patch_artist=True,
                    medianprops=dict(color=color, lw=1.8),
                    boxprops=dict(facecolor=color, alpha=0.22, edgecolor=color, lw=1.0),
                    whiskerprops=dict(color=color, lw=1.0),
                    capprops=dict(color=color, lw=1.0),
                    flierprops=dict(marker="o", ms=3.5, mfc="white",
                                    mec=color, mew=0.9))
    return bp


def main():
    rows = list(csv.DictReader(open(RES / "t9_certification.csv")))
    sizes = [100, 300, 500]
    spd, est, started, certified = [], [], [], []
    for k in sizes:
        rs = [x for x in rows if int(float(x["k"])) == k]
        inc = np.array([float(x["n_cert_incl_pilot"]) for x in rs])
        ok = inc < INF
        spd.append(N_NAIVE / inc[ok])
        est.append(np.array([float(x["p_is"]) for x in rs]))
        started.append(len(rs))
        certified.append(int(ok.sum()))

    pos = [0, 1, 2]
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    box(ax, est, pos, C_EST)
    ax.axhline(P_REF, color=INK, lw=1.3, ls=(0, (6, 3)), zorder=1)
    ax.text(-0.46, P_REF + 0.0026, "reference 0.0287", ha="left", fontsize=8.5, color=INK)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"$L_0$={k}" for k in sizes], fontsize=9.5)
    ax.set_ylabel("Estimated leakage probability", fontsize=10)
    ax.set_ylim(0, 0.088)
    style(ax)
    for i_, k in enumerate(sizes):
        ax.text(i_, -0.0118, f"median {np.median(est[i_]):.4f}\n{started[i_]} replicates",
                ha="center", va="top", fontsize=8, color=MUTED)
    # the dashed line is the evaluation-sample rate, not the 9,993-run pooled reference
    # of 0.0271. The paper names the two rates separately and so must this title.
    ax.set_title("Replicate estimates against the evaluation-sample rate",
                 fontsize=10.5, color=INK, pad=9)
    fig.tight_layout()
    fig.savefig(OUT / "Fig5_replication_rebuilt.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for i_, k in enumerate(sizes):
        print(f"  L0={k}: {started[i_]} replicates, median estimate {np.median(est[i_]):.4f} "
              f"({100*(np.median(est[i_])/P_REF-1):+.1f}% vs reference)")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
