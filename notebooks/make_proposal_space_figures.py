"""
make_proposal_space_figures.py — per-batch proposal-space scatter (paper Fig-1-style,
A/B panels) for the fresh-MRST validation cases (T9-RUN).

Panel A: the pilot batch (k=300 pool realizations) in the plane of the case's two
leading sensitive PCs (standardized scores), colored by leakage percentage.
Panel B: same pilot points + the M fresh IS draws from g' = 0.5f + 0.5g (red open
circles; red-filled = the draws that leaked in the fresh MRST runs).

Axis naming: score index j < 9 -> PC{j+1}-surf, else PC{j-8}-phi (pool PCA layout:
9 surface PCs then 266 porosity PCs).

Pure numpy + matplotlib. Outputs:
  figures/validation/proposal_space_<tag>.png   (A/B pair per case)
  figures/validation/proposal_space_grid.png    (panel B for all six cases)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
VDIR = HERE / "mrst_validation"
FIGDIR = HERE.parent / "figures" / "validation"
LEAK_THR = 0.001
ORDER = ["paper", "worst", "p25", "median", "p75", "nocert"]

# Appendix C names these six replicates in this order. The manifests' seed tags
# ("k300_s17") carry the vocabulary Reviewer 3 item 8 asked to be removed -- "k" for the
# initial batch size and "s" for seeds -- and are not printed.
NAMES = {
    "paper": "Anchor",
    "worst": "Worst replicate",
    "p25": "25th percentile",
    "median": "Median",
    "p75": "75th percentile",
    "nocert": "False alarm",
}

def pc_name(j):
    return f"PC{j+1}-surf" if j < 9 else f"PC{j-8}-phi"

def load_case(tag, pool_scores, leak_frac):
    d = VDIR / tag
    man = json.load(open(d / "manifest.json"))
    sc = np.load(d / "scores.npz")
    pilot_idx, sens, mu, sd = sc["pilot_idx"], sc["sens"], sc["mu"], sc["sd"]
    fz = (pool_scores[pilot_idx][:, sens] - mu) / sd          # pilot, standardized
    leak_pct = leak_frac[pilot_idx] * 100.0
    idx = np.load(d / "present_idx.npy")
    z = sc["z"][idx]                                          # fresh draws, standardized
    vol = np.load(d / "vol.npy")[idx]; tot = np.load(d / "totVol.npy")[idx]
    h_fresh = ((tot - vol.sum(1)) / tot > LEAK_THR)
    # which mixture branch dominates each draw: g/f = 2/w - 1 (w = f/(.5f+.5g))
    w = np.load(d / "weights.npy")[idx]
    g_dom = (2.0 / np.clip(w, 1e-12, None) - 1.0) > 1.0       # g(m) > f(m)
    return man, sens, fz, leak_pct, z, h_fresh, g_dom

def panel(ax, sens, fz, leak_pct, z=None, h_fresh=None, g_dom=None, vmax=None):
    a, b = 0, 1                                               # two leading sensitive PCs
    order = np.argsort(leak_pct)                              # draw leakers on top
    sc = ax.scatter(fz[order, a], fz[order, b], c=leak_pct[order], cmap="Blues",
                    vmin=0, vmax=vmax, s=26, edgecolors="0.4", linewidths=0.5)
    if z is not None:
        fb = ~g_dom
        ax.scatter(z[fb, a], z[fb, b], facecolors="none", edgecolors="#e69f00",
                   s=30, linewidths=0.9,
                   label=f"defensive prior branch of g\u2032 ({int(fb.sum())})")
        ax.scatter(z[g_dom, a], z[g_dom, b], facecolors="none", edgecolors="red",
                   s=34, linewidths=1.1,
                   label=f"failure-targeting branch, g(m)>f(m) ({int(g_dom.sum())})")
        if h_fresh is not None and h_fresh.any():
            ax.scatter(z[h_fresh, a], z[h_fresh, b], color="red", s=34,
                       label=f"fresh draws that leaked ({int(h_fresh.sum())})")
    ax.set_xlabel(pc_name(sens[a])); ax.set_ylabel(pc_name(sens[b]))
    ax.grid(alpha=0.2)
    return sc

def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    pool_scores = np.load(HERE / "pool_scores_275.npy")
    leak_frac = np.load(HERE.parent / "data" / "real_paper_data" / "pool_empirical"
                        / "pool_leak_fraction_full.npy")
    cases = {t: load_case(t, pool_scores, leak_frac) for t in ORDER if (VDIR / t).is_dir()}
    for tag, (man, sens, fz, leak_pct, z, h_fresh, g_dom) in cases.items():
        vmax = max(leak_pct.max(), 0.5)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True, sharey=True)
        panel(axes[0], sens, fz, leak_pct, vmax=vmax)
        axes[0].set_title("A — initial batch colored by leakage %", fontsize=10, loc="left")
        sc = panel(axes[1], sens, fz, leak_pct, z, h_fresh, g_dom, vmax=vmax)
        axes[1].set_title("B — with the fresh draws from g\u2032(m)", fontsize=10, loc="left")
        cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02); cb.set_label("Leakage %")
        axes[1].legend(fontsize=8, loc="upper right")
        fig.suptitle(f"{NAMES.get(tag, tag)} — proposal space: initial-batch failures and "
                     f"the {len(z)} fresh draws, in this replicate's own two leading "
                     f"selected components", fontsize=11)
        fig.savefig(FIGDIR / f"proposal_space_{tag}.png", dpi=150,
                    bbox_inches="tight"); plt.close(fig)
        print(f"wrote proposal_space_{tag}.png")
    # two-line panel titles need room, or the lower row collides with the upper row's
    # x-axis labels
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.4),
                             gridspec_kw={"hspace": 0.42, "top": 0.86, "bottom": 0.06})
    for ax, tag in zip(axes.ravel(), ORDER):
        if tag not in cases:
            continue
        man, sens, fz, leak_pct, z, h_fresh, g_dom = cases[tag]
        sc = panel(ax, sens, fz, leak_pct, z, h_fresh, g_dom,
                   vmax=max(leak_pct.max(), 0.5))
        nf = int(h_fresh.sum())
        ax.set_title(f"{NAMES.get(tag, tag)}\n{nf} of {len(z)} fresh draws leaked  ·  "
                     f"{pc_name(sens[0])} vs {pc_name(sens[1])}", fontsize=9)
        ax.legend(fontsize=6.5, loc="upper right")
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.02); cb.set_label("Leakage %")
    fig.suptitle("Proposal space, all six replicates — initial batch (blue-scaled) and fresh "
                 "draws from g\u2032: red = failure-targeting branch, orange = defensive prior "
                 "branch (the deliberate spread of the mixture).\nEach panel is drawn in that "
                 "replicate's own two leading selected components, named on its axes, so the "
                 "projection differs from panel to panel.", fontsize=11)
    fig.savefig(FIGDIR / "proposal_space_grid.png", dpi=200, bbox_inches="tight")
    print("wrote proposal_space_grid.png")

if __name__ == "__main__":
    main()
