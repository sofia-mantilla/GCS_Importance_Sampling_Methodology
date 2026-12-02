"""Fig. 4 panels A and B, keeping the submitted layout but encoding outcomes.

The submitted panel B draws the 300 proposal realizations as plain open circles, so a
reader sees where the proposal sampled but not that 95 of those draws leaked against
the initial batch's 9. Layout, axes and panel labelling follow the submitted figure;
the only change is that leaking realizations are marked in both panels.

Panel C of the submitted figure is dropped. It was drawn in a different PCA basis,
which Reviewer 3 objects to, and removing it resolves that item.

Run:  .venv/bin/python notebooks/make_scatter_outcomes.py
Output: figures/Fig4_scatter_outcomes.png
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
INPUTS = HERE.parent / "data" / "Inputs_for_Final_Script_after_IS_Simulation"

C_LEAK = "#C2410C"     # leaking realizations, both panels
C_PROP = "#7B3FA0"     # proposal draws that did not leak
C_PRIOR = "#9AA1AA"    # prior realizations that did not leak
C_BACK = "#DEE1E5"     # prior shown behind the proposal, panel B
INK, MUTED = "#1F2933", "#6B7280"


def frame(ax, label, title, loc="lower left"):
    ax.set_xlabel("PC1-surf", fontsize=9.5)
    for s in ax.spines.values():
        s.set_color(MUTED); s.set_linewidth(0.8)
    ax.tick_params(labelsize=8.5, colors=INK, length=3)
    ax.grid(color=MUTED, alpha=0.15, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10, color=INK, pad=7)
    ax.text(0.028, 0.955, label, transform=ax.transAxes, fontsize=12.5,
            fontweight="bold", color=INK, va="top")
    leg = ax.legend(fontsize=8.2, frameon=True, loc=loc,
                    handletextpad=0.4, borderpad=0.45, framealpha=0.92,
                    edgecolor="#D5D9DF")
    leg.get_frame().set_linewidth(0.7)
    for t in leg.get_texts():
        t.set_color(INK)


def main():
    f = pickle.load(open(INPUTS / "f_m_Inputs_for_Final_Script_after_IS_Simulation.pkl", "rb"))
    prior = np.asarray(f.data)[:, :2]                     # PC1-surf, PC6-surf
    prop = np.load(INPUTS / "RS_failure_sensitive_scores.npy")[:, :2]
    hp = np.load(INPUTS / "h_1_models_leaking.npy")
    hq = np.load(INPUTS / "h_1_models_leaking_IS.npy")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 3.3), sharex=True, sharey=True)

    # --- A: the initial batch
    ok = hp == 0
    a1.scatter(prior[ok, 0], prior[ok, 1], s=19, facecolor="none", edgecolor=C_PRIOR,
               linewidth=0.9, zorder=2, label=f"no leak ({int(ok.sum())})")
    a1.scatter(prior[~ok, 0], prior[~ok, 1], s=34, color=C_LEAK, zorder=4,
               label=f"leaked ({int((~ok).sum())})")
    frame(a1, "A", "Initial 300-realization batch")
    a1.set_ylabel("PC6-surf", fontsize=9.5)

    # --- B: proposal draws over the prior
    okq = hq == 0
    a2.scatter(prior[:, 0], prior[:, 1], s=16, facecolor="none", edgecolor=C_BACK,
               linewidth=0.8, zorder=1, label="initial batch")
    a2.scatter(prop[okq, 0], prop[okq, 1], s=19, facecolor="none", edgecolor=C_PROP,
               linewidth=0.9, zorder=2, label=f"$g(\\mathbf{{m}})$, no leak ({int(okq.sum())})")
    a2.scatter(prop[~okq, 0], prop[~okq, 1], s=34, color=C_LEAK, zorder=4,
               label=f"$g(\\mathbf{{m}})$, leaked ({int((~okq).sum())})")
    frame(a2, "B", "Proposal draws over the prior", loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "Fig4_scatter_outcomes.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Fig4_scatter_outcomes.png  A: {int(hp.sum())}/{len(hp)} leaked | "
          f"B: {int(hq.sum())}/{len(hq)} leaked")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
