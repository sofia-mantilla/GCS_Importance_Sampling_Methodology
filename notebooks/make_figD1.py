"""Fig. D1 -- pairwise projections of four of the seven sensitive components.

Rebuilt 2026-11-23. The figure was first produced on 2026-07-20 from the f_m / g_m kernel
density pickles, but its plotting code was never committed, so this script restores it.
The inputs identify themselves: `f_m.data` is the 300-run initial batch in the seven
sensitive components, standardized, and its first four columns reproduce the published
panels' axis ranges exactly (-1.638 to 1.477, -2.144 to 2.404, -2.097 to 2.525, -2.242 to
2.861), which fixes the column order as PC1-surf, PC6-surf, PC3-surf, PC7-surf -- DGSA
sensitivity order, not PC-index order. `g_m` is the leakage-conditioned density fitted to
the nine failures, and its value on those 300 points tops out at 0.0063, matching the
published colour bar.

Why it is rebuilt at all: Reviewer 3 item 8 counted three different numbers of principal
components in the paper. `tools/apply_final_text.py` answered that by changing Appendix D's
caption and body from "the four most sensitive principal components" to "four of the seven
sensitive components". The title inside the image still read "the four most sensitive",
so the figure carried the exact phrase the caption fix removed. Only the title changes
here; every plotted point is as it was.

The data are the operator's and are not released. Nothing this script reads is committed.

Usage:  .venv/bin/python notebooks/make_figD1.py
"""
import pickle
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DDIR = HERE.parent / "data" / "Inputs_for_Final_Script_after_IS_Simulation"
STEM = "_Inputs_for_Final_Script_after_IS_Simulation.pkl"
OUT = HERE.parent / "figures" / "FigE_pairwise_top4.png"

# columns 0-3 of the seven sensitive scores, in DGSA sensitivity order
NAMES = ["PC1-surf", "PC6-surf", "PC3-surf", "PC7-surf"]


def main():
    f_m = pickle.load(open(DDIR / f"f_m{STEM}", "rb"))
    g_m = pickle.load(open(DDIR / f"g_m{STEM}", "rb"))
    X = np.asarray(f_m.data)
    if X.shape != (300, 7):
        raise SystemExit(f"expected the 300x7 initial batch, got {X.shape}")
    dens = np.asarray(g_m.pdf(X))
    order = np.argsort(dens)              # draw the leakage-prone points on top

    # the colour bar is attached with ax=axes, so tight_layout cannot run; the spacing
    # is set here or the y-axis labels overlap the panel to their left
    fig, axes = plt.subplots(2, 3, figsize=(10.33, 6.67),
                             gridspec_kw={"wspace": 0.34, "hspace": 0.32,
                                          "left": 0.07, "top": 0.90, "bottom": 0.09})
    for ax, (a, b) in zip(axes.ravel(), combinations(range(4), 2)):
        sc = ax.scatter(X[order, a], X[order, b], c=dens[order], cmap="Blues",
                        vmin=0, vmax=dens.max(), s=38, edgecolors="0.25",
                        linewidths=0.6)
        ax.set_xlabel(NAMES[a], fontsize=11)
        ax.set_ylabel(NAMES[b], fontsize=11)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=9)

    cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("g(m) density (leakage-conditioned)", fontsize=11)
    fig.suptitle("Pairwise projections of four of the seven sensitive principal "
                 "components (initial 300-run batch)", fontsize=13)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    w = int(10.33 * 300)
    print(f"wrote {OUT}  ({w}x{int(6.67 * 300)} px, {w / 6.5:.0f} dpi at 6.50 in)")


if __name__ == "__main__":
    main()
