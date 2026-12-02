"""Failure enrichment: what the proposal buys, counted directly.

300 draws from the prior contain 9 leaking realizations. 300 draws from the
leakage-conditioned proposal contain 95. Same simulation budget, 10.6 times more
failures observed. This is the mechanism of the method stated without reference to
any convention, threshold, bound or estimator choice.

Run:  .venv/bin/python notebooks/make_enrichment_figure.py
Output: figures/FigZ_enrichment.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
INPUTS = HERE.parent / "data" / "Inputs_for_Final_Script_after_IS_Simulation"

C_FAIL = "#C2410C"
C_OK = "#E3E5E8"
INK, MUTED = "#1F2933", "#6B7280"
COLS, ROWS = 25, 12          # 300 cells


def waffle(ax, h, title, subtitle):
    """One cell per realization, in draw order; filled cells are leaks."""
    n = len(h)
    for i in range(n):
        r, c = divmod(i, COLS)
        ax.add_patch(Rectangle((c, ROWS - 1 - r), 0.86, 0.86,
                               facecolor=C_FAIL if h[i] else C_OK,
                               edgecolor="none"))
    ax.set_xlim(-0.4, COLS + 0.2)
    ax.set_ylim(-0.4, ROWS + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10, color=INK, pad=6)
    ax.text(COLS / 2, -1.5, subtitle, ha="center", va="top",
            fontsize=9.5, color=INK)


def main():
    h_prior = np.load(INPUTS / "h_1_models_leaking.npy")
    h_prop = np.load(INPUTS / "h_1_models_leaking_IS.npy")
    n_prior, n_prop = int(h_prior.sum()), int(h_prop.sum())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    waffle(a1, h_prior, "Drawn from the prior",
           f"{n_prior} leaks in {len(h_prior)} simulations   ({100*n_prior/len(h_prior):.1f}%)")
    waffle(a2, h_prop, "Drawn from the proposal",
           f"{n_prop} leaks in {len(h_prop)} simulations   ({100*n_prop/len(h_prop):.1f}%)")

    fig.subplots_adjust(wspace=0.12)
    fig.tight_layout()
    fig.savefig(OUT / "FigZ_enrichment.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  FigZ_enrichment.png  prior {n_prior}/{len(h_prior)}, "
          f"proposal {n_prop}/{len(h_prop)}, "
          f"enrichment {(n_prop/len(h_prop))/(n_prior/len(h_prior)):.1f}x")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
