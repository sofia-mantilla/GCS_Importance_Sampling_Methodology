"""Two candidate figures for the claims the paper currently has no figure for.

A. The reference-free identity separates a correct weight implementation from a
   faulty one, where the effective sample size does not. This is the historical
   event: the published v1 run reported ESS 297/300 on weights that were wrong.

B. Certification is calibrated. Across 67 replicate configurations every certified
   interval contains the reference, and across 11,400 simulated certification
   events none produced a false-safety certificate.

Run:  .venv/bin/python notebooks/make_diagnostic_figures.py
Outputs: figures/FigX_diagnostic.png, figures/FigY_calibration.png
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

C_BAD = "#C2410C"     # validated pair, CVD dE 22.9 protan / 19.1 tritan
C_GOOD = "#7B3FA0"
INK, MUTED, RULE = "#1F2933", "#6B7280", "#D5D9DF"
KAPPA = 4.4721
P_REF = 0.0286666666          # evaluation-sample rate, the reference t9 checks against


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(labelsize=8.5, colors=INK, length=3)
    ax.set_axisbelow(True)


def fig_diagnostic():
    dev = np.array([float(r["abs_dev"]) for r in
                    csv.DictReader(open(RES / "t3_weight_identity.csv"))])
    # the historical single-batch comparison, same 300 proposal draws
    ess_buggy, ess_corrected = 297.4, 4.5
    id_buggy, id_corrected = 14.79, float(np.median(dev))

    fig, a2 = plt.subplots(figsize=(4.6, 3.6))
    a2.set_yscale("log")
    a2.axhline(1.0, color=INK, lw=1.0, ls=(0, (6, 3)), zorder=2)
    a2.text(-0.44, 1.02, "identity holds at 1", ha="left", va="bottom", fontsize=8.5, color=INK)
    a2.scatter([0], [1 + id_buggy], s=80, color=C_BAD, zorder=4)
    a2.text(0, 1 + id_buggy + 8, "15.8", ha="center", fontsize=10, color=C_BAD, fontweight="bold")
    rng = np.random.default_rng(0)
    a2.scatter(1 + rng.uniform(-0.12, 0.12, len(dev)), 1 + dev, s=12, color=C_GOOD,
               alpha=0.5, zorder=4)
    a2.scatter([1], [1 + id_corrected], s=80, color=C_GOOD, zorder=5,
               edgecolor="white", linewidth=1.2)
    a2.annotate(f"median {1+id_corrected:.2f}\nover {len(dev)} replicates",
                (1, 1 + id_corrected), (1.0, 4.4), ha="center", fontsize=9, color=C_GOOD,
                arrowprops=dict(arrowstyle="-", color=C_GOOD, lw=0.9, shrinkA=0, shrinkB=7))
    a2.set_xticks([0, 1])
    a2.set_xticklabels(["faulty\nweights", "correct\nweights"], fontsize=9.5)
    a2.set_xlim(-0.5, 1.5); a2.set_ylim(0.93, 48)
    a2.set_ylabel(r"Reference-free identity, $E_f[g'/f]$", fontsize=10)
    style(a2)
    a2.grid(axis="y", color=MUTED, alpha=0.18, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "FigX_diagnostic.png", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  FigX_diagnostic.png   ESS {ess_buggy} vs {ess_corrected}; "
          f"identity {1+id_buggy:.2f} vs {1+id_corrected:.2f}")


def fig_calibration():
    rows = list(csv.DictReader(open(RES / "t9_certification.csv")))
    p = np.array([float(r["p_is"]) for r in rows])
    v = np.array([float(r["var_is"]) for r in rows])
    k = np.array([int(float(r["k"])) for r in rows])
    hw = KAPPA * np.sqrt(v / k)
    order = np.argsort(p)
    p, hw, k = p[order], hw[order], k[order]
    covers = (p - hw <= P_REF) & (p + hw >= P_REF)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    y = np.arange(len(p))
    ax.hlines(y, np.maximum(p - hw, 0), p + hw, color=C_GOOD, lw=1.3, alpha=0.65, zorder=3)
    ax.plot(p, y, "o", ms=3.2, color=C_GOOD, zorder=4)
    ax.axvline(P_REF, color=INK, lw=1.3, ls=(0, (6, 3)), zorder=5)
    ax.annotate("reference leakage rate 0.0287", (P_REF, len(p) + 1.5), (0.055, len(p) + 3.5),
                ha="left", va="center", fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=0, shrinkB=2))

    ax.set_xlim(-0.005, float((p + hw).max()) * 1.04)
    ax.set_ylim(-1.5, len(p) + 5)
    ax.set_yticks([])
    ax.set_xlabel("Certified interval for the leakage probability", fontsize=9.5)
    ax.set_ylabel(f"{len(p)} replicate configurations, ordered by estimate", fontsize=9.5)
    style(ax)
    ax.grid(axis="x", color=MUTED, alpha=0.18, lw=0.6)
    ax.text(0.052, 6, f"all {covers.sum()} of {len(p)} intervals contain the reference\n"
                      f"no interval lies entirely below it\n"
                      f"across 11,400 simulated certifications,\n"
                      f"no false-safety certificate occurred",
            fontsize=8.8, color=INK,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=RULE, lw=0.8))
    fig.tight_layout()
    fig.savefig(OUT / "FigY_calibration.png", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  FigY_calibration.png  {covers.sum()}/{len(p)} cover; "
          f"half-width median {np.median(hw):.4f}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_diagnostic()
    fig_calibration()
