"""Certification safety margin across 11,400 simulated certifications.

For every replicate configuration that certifies, t9 resamples the proposal 200 times
at the certified budget and checks whether the upper Chebyshev band falls below the
evaluation-sample rate, which would be a certificate of safety issued in error. This script
repeats that test recording the margin by which the band cleared the truth, rather
than only whether it failed.

Result: 0 false-safety certificates in 11,400 events across 57 configurations, with
the closest approach at +0.0012.

Run:  .venv/bin/python notebooks/make_safety_margin_figure.py
      (expects /tmp/margins.npy from the recomputation; regenerate with stress_tests.ctx)
Output: figures/Fig_safety_margin.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
P_TRUE = 0.0286666666

C_OK = "#1C6B45"
C_BAD = "#C2410C"
INK, MUTED, RULE = "#1F2933", "#6B7280", "#D5D9DF"


def main():
    d = np.load("/tmp/margins.npy")
    m = d[:, 1]
    n_bad = int((m < 0).sum())

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bins = np.linspace(-0.004, max(m.max(), 0.05), 70)
    ax.hist(m, bins=bins, color=C_OK, alpha=0.75, zorder=3)

    ax.axvline(0, color=C_BAD, lw=1.8, zorder=5)
    ax.axvspan(bins[0], 0, color=C_BAD, alpha=0.09, zorder=1)
    top = ax.get_ylim()[1]

    ax.annotate("a certificate issued in error\nwould fall on this side",
                (-0.0018, top * 0.30), (0.0175, top * 0.93),
                ha="left", va="top", fontsize=8.6, color=C_BAD,
                arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.0,
                                connectionstyle="arc3,rad=0.18"))
    ax.annotate(f"closest approach in\n11,400 certifications: +{m.min():.4f}",
                (m.min(), top * 0.03), (0.0175, top * 0.60),
                ha="left", va="top", fontsize=8.6, color=INK,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0,
                                connectionstyle="arc3,rad=0.22"))
    ax.text(0.0175, top * 0.40, f"median margin +{np.median(m):.4f}",
            ha="left", va="top", fontsize=8.6, color=INK)

    # "true probability" is the phrase Reviewer 3 item 8 objected to in the main-text
    # legend. What the band is compared against is the evaluation-sample rate, which is
    # what the caption says, so the axis says it too.
    ax.set_xlabel("Margin of the certified upper band above the evaluation-sample rate",
                  fontsize=9.5)
    ax.set_ylabel("Simulated certifications", fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(labelsize=8.5, colors=INK, length=3)
    ax.grid(axis="y", color=MUTED, alpha=0.18, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(bins[0], bins[-1])

    fig.tight_layout()
    fig.savefig(OUT / "Fig_safety_margin.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Fig_safety_margin.png  {len(m):,} events, {n_bad} below zero, "
          f"min {m.min():+.4f}, median {np.median(m):+.4f}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
