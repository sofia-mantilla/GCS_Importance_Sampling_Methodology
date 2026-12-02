"""
make_validation_figures.py — Fig-C1-style running-estimate plot for each fresh-MRST
validation case (T9-RUN), plus a 2x3 overview grid.

Per panel, the figure shows:
  * dark navy: the initial batch's naive running mean (L_0 pool members, outcomes known)
    — context: this is the batch the proposal was built from;
  * purple, from the break onward: the running self-normalized estimate over the FRESH
    MRST draws only, with a 95% bootstrap interval recomputed at every prefix.

The interval is `compare_mrst_validation.snis_ci`, the same function that produces the
Appendix C table, so the curve's endpoint interval equals the table's row by construction.
It replaces a Chebyshev band built on Var ~ p(1-p)/ESS. That form is the one Reviewer 4
item 2 had removed from Eq. 18, and it disagreed with the table by a factor of three at
the endpoint -- two intervals for one number, in one appendix.

Why fresh-only (not a combined naive+IS line like the main-text running figure): the
fresh draws are iid from g' = 0.5f + 0.5g with exact exported weights, so the running
self-normalized estimate is valid at EVERY prefix, and its endpoint equals
compare_mrst_validation.py's per-replicate number. A combined initial+fresh running line
would need the 300:50 balance heuristic and is only consistent at the final index —
misleading as a curve. The visual break is honest: two different estimators, clearly
separated.

Labelling (revision round 2, Reviewer 3 item 8). The reviewer asked for the appendix
figure to use the manuscript's own symbols. Four things changed here and nowhere else:

  * k  ->  L_0        the initial batch size, as Table 1 and the replication section
                      write it. "k" appeared in no other part of the paper.
  * M  ->  L_IS       the number of fresh draws, Table 1's symbol for realizations drawn
                      from the proposal. The count now sits in each panel title rather
                      than in the shared legend, which previously reported the anchor's
                      49 for all six panels (five of them have 50).
  * "seeds" -> "replicates", and the per-panel seed tags (k300_s17 and the like) are
                      replaced by the names Appendix C already uses: anchor, worst,
                      25th/50th/75th percentile, false alarm.
  * "SNIS" ->         spelled out as "self-normalized estimate". The acronym was never
                      defined in the manuscript.

Two further labels were wrong rather than merely undefined and are corrected with them:
"pool truth" becomes "pooled reference", the term the Results section uses and the same
overclaim Reviewer 3 objected to in the main-text legend; and the x axis, previously
"Sample index (l)", becomes "Cumulative forward simulations", which is what it actually
counts — the purple curve's estimate at position L_0 + j uses j fresh draws, not L_0 + j.

Pure numpy + matplotlib. Outputs: figures/validation/val_fig4_<tag>.png + _grid.png
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_mrst_validation import snis_ci

HERE = Path(__file__).resolve().parent
VDIR = HERE / "mrst_validation"
FIGDIR = HERE.parent / "figures" / "validation"
P_RISK = 0.04
LEAK_THR = 0.001
N_BOOT = 10000                    # as in compare_mrst_validation.snis_ci
ORDER = ["paper", "worst", "p25", "median", "p75", "nocert"]

# Appendix C names these six replicates in this order; the seed tags in the manifests
# ("k300_s17") carry the retired vocabulary and are not printed.
NAMES = {
    "paper": "Anchor",
    "worst": "Worst replicate",
    "p25": "25th percentile",
    "median": "Median",
    "p75": "75th percentile",
    "nocert": "False alarm",
}

def load_case(tag, pool_h1):
    d = VDIR / tag
    man = json.load(open(d / "manifest.json"))
    pilot_idx = np.load(d / "scores.npz")["pilot_idx"]
    h_pilot = pool_h1[pilot_idx].astype(float)
    idx = np.load(d / "present_idx.npy")
    vol = np.load(d / "vol.npy")[idx]
    tot = np.load(d / "totVol.npy")[idx]
    h_fresh = ((tot - vol.sum(1)) / tot > LEAK_THR).astype(float)
    w_fresh = np.load(d / "weights.npy")[idx]
    return man, h_pilot, h_fresh, w_fresh

def running_snis(w, h):
    """Running self-normalized estimate and its 95% bootstrap interval at every prefix.

    The interval at the last prefix is exactly the Appendix C table's row: same function,
    same resample count, same seed. Early prefixes are honestly wide; at a single draw the
    resample is degenerate and the interval collapses onto the estimate.
    """
    p = np.cumsum(w * h) / np.cumsum(w)
    lo = np.empty_like(p)
    hi = np.empty_like(p)
    for j in range(1, len(w) + 1):
        _, lo[j - 1], hi[j - 1] = snis_ci(w[:j], h[:j], n_boot=N_BOOT, seed=0)
    return p, lo, hi

def draw(ax, tag, man, h_pilot, h_fresh, w_fresh, p_ref, full=True, ylabel=True):
    k, m = len(h_pilot), len(h_fresh)
    p, lo, hi = running_snis(w_fresh, h_fresh)
    l_p = np.arange(1, k + 1)
    l_f = np.arange(k + 1, k + m + 1)
    ax.plot(l_p, np.cumsum(h_pilot) / l_p, color="#1a3a5c", lw=1.8,
            label="Initial batch, naïve running mean")
    ax.plot(l_f, p, color="#8e1f6b", lw=2.0,
            label=r"Fresh draws from $g' = 0.5f + 0.5g$: running self-normalized estimate")
    ax.fill_between(l_f, lo, hi, color="#8e1f6b", alpha=0.18,
                    label="95% bootstrap interval")
    ax.axhline(P_RISK, color="green", ls="--", lw=1.2, label=r"$p_{\rm risk} = 0.04$")
    ax.axhline(p_ref, color="0.35", ls=":", lw=1.4,
               label=f"pooled reference $p$ = {p_ref:.4f}")
    ax.axvline(k + 0.5, color="0.6", lw=0.8, ls="-")
    ax.plot([l_f[-1]], [p[-1]], "o", color="#8e1f6b", ms=5)
    nf = int(h_fresh.sum())
    ess = w_fresh.sum() ** 2 / (w_fresh ** 2).sum()
    ax.set_title(f"{NAMES.get(tag, tag)}\n"
                 f"$L_0$ = {k}, $L_\\mathrm{{IS}}$ = {m}, fresh estimate {p[-1]:.4f}, "
                 f"{nf} fresh failures, ESS {ess:.0f}\n"
                 f"95% interval [{lo[-1]:.3f}, {hi[-1]:.3f}]",
                 fontsize=10 if full else 9)
    ax.set_xlim(0, k + m + 8); ax.set_ylim(0, 0.20)
    ax.set_xlabel("Cumulative forward simulations")
    if ylabel:
        ax.set_ylabel(r"Running $CO_2$ leakage probability")
    if full:
        ax.legend(fontsize=8, loc="upper right")

def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    pool_h1 = np.load(HERE.parent / "data" / "real_paper_data" / "pool_empirical"
                      / "pool_h1_full.npy")
    p_ref = float(pool_h1.mean())
    cases = {t: load_case(t, pool_h1) for t in ORDER if (VDIR / t).is_dir()}
    for tag, (man, hp, hf, wf) in cases.items():
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        draw(ax, tag, man, hp, hf, wf, p_ref)
        fig.suptitle("Fresh-MRST end-to-end validation — initial-batch context and "
                     "fresh-only running self-normalized estimate", fontsize=11, y=0.99)
        fig.tight_layout()
        fig.savefig(FIGDIR / f"val_fig4_{tag}.png", dpi=150); plt.close(fig)
        print(f"wrote val_fig4_{tag}.png")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8), sharey=True)
    for j, (ax, tag) in enumerate(zip(axes.ravel(), ORDER)):
        if tag in cases:
            draw(ax, tag, *cases[tag], p_ref, full=False, ylabel=(j % 3 == 0))
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Fresh-MRST validation, all six replicates — initial-batch naïve running "
                 "mean (dark) and fresh-only running self-normalized estimate "
                 "(purple, 95% bootstrap interval)", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGDIR / "val_fig4_grid.png", dpi=200, bbox_inches="tight")
    print("wrote val_fig4_grid.png")

if __name__ == "__main__":
    main()
