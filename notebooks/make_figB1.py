"""Fig. B1 -- the h1-only versus h1+h2 DGSA screening ablation.

The figure has no upstream generator in this repository. It was rebuilt on 2026-07-28 from
bar heights pixel-calibrated against the original's y-axis ticks, recorded in
`docs/claude_sessions/2026-07-28-final-figures-b1-phat-l.md` and in
`final_paper_figures/README.md`, so that the title could be corrected to name the CO2
saturation response. Those same heights are the constants below; nothing is recomputed
here, and the script exists so the figure is reproducible rather than a one-off export.

Rebuilt again 2026-11-23 for Reviewer 3 item 8. The categories were written
`paper, s1, s2, s3, s4, s5`: `s` for seeds, which is the vocabulary the revision replaced
with "replicates" everywhere else, and "paper" for what the manuscript now calls the
anchor. Only the labels change; every bar height is as it was.

The "anchor" bar reads 2.91x rather than the 2.48x quoted in Appendix B, and that is
deliberate. The bars are recomputed inside the screening comparison itself, with
DGSA_Light at 300 bootstrap resamples rather than the 3,000 used for the paper's own
selection. Appendix B says so in the text, and no body text quotes these values. Only the
h1-only versus h1+h2 contrast within a column should be read from this figure.

Usage:  .venv/bin/python notebooks/make_figB1.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "figures" / "h2_matters.png"

LABELS = ["Anchor", "Replicate 1", "Replicate 2", "Replicate 3", "Replicate 4",
          "Replicate 5"]
H1_ONLY = [0.89, 1.05, 0.88, 0.77, 0.59, 0.83]
H1_H2 = [2.91, 3.28, 1.94, 2.13, 1.71, 1.49]

C_H1 = "#c1655c"
C_BOTH = "#2b7a99"
C_RULE = "#e8295b"


def main():
    x = np.arange(len(LABELS))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    ax.bar(x - w / 2, H1_ONLY, w, color=C_H1, edgecolor="black", linewidth=0.8,
           label="DGSA on $h_1$ only")
    ax.bar(x + w / 2, H1_H2, w, color=C_BOTH, edgecolor="black", linewidth=0.8,
           label="DGSA on $h_1$ + $h_2$ (the paper's screening)")
    ax.axhline(1.0, color=C_RULE, ls="--", lw=1.8)

    ax.set_title("The CO$_2$ saturation response ($h_2$) is what makes selection work",
                 fontsize=12)
    ax.set_ylabel("speed-up vs naïve MC", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=10)
    ax.set_ylim(0, 3.5)
    ax.legend(fontsize=9.5, loc="upper right")
    ax.tick_params(labelsize=10)
    fig.tight_layout()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"wrote {OUT}  ({6.5 * 300:.0f}x{3.9 * 300:.0f} px, "
          f"{6.5 * 300 / 4.0:.0f} dpi at its 4.00 in placement)")


if __name__ == "__main__":
    main()
