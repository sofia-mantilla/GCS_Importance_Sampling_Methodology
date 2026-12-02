"""Fig. E1 -- the two-dimensional illustration of the importance-sampling mechanics.

Rebuilt 2026-11-23. The figure came from the author's own 2D_Importance_Sampling notebook
and its plotting code was never committed, so this script restores it on top of
`synth_rerun_final.py`, which reproduces the manuscript's numbers exactly from the same
fixed seeds (target density 1.85 at the tail point; 2.19, 5.25 and 1.74 for the direct,
unweighted and weighted estimates, giving the log-errors +0.17, +1.04 and -0.06 that
Appendix E reports).

Why it is rebuilt: the published figure labels the purple cross in panel B
"mu_g(weighted)", while the caption and the body text both call it mu_IS. One symbol,
two names, in a paper whose Reviewer 3 item 8 is about exactly that. The panel titles
read "Target & Unweighted Proposal Distributions" and "Target & (Un)Weighted Proposal
Distributions", where the second panel is the weighted one and the "(Un)" says the
opposite of what the panel shows.

Everything plotted is recomputed from the same construction, so the figure is the same
figure. Points are coloured by normalized importance weight, as in the original.

Usage:  .venv/bin/python notebooks/make_figE1.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal, gaussian_kde

OUT = Path(__file__).resolve().parent.parent / "figures" / "FigE1_2d_example.png"

A_THR, B_THR = 2.25, 1.0
EPS_DEF, SCALE_G, LAMBDA_MU = 0.05, 2.0, 0.2


def build():
    """The construction of synth_rerun_final.py, verbatim in its seeds and knobs."""
    np.random.seed(0)
    a_t = np.random.normal(2.0, 0.2, 500)
    b_t = np.random.normal(2.0, 0.3, 500) * (a_t * 0.2)
    XY = np.vstack([a_t, b_t])
    mu_f, cov_f = XY.mean(axis=1), np.cov(XY)
    f_dist = multivariate_normal(mu_f, cov_f)

    ta_, tb_ = np.percentile(a_t, 60), np.percentile(b_t, 60)
    tail = XY[:, (a_t > ta_) & (b_t > tb_)]
    mu_g, cov_g = tail.mean(axis=1), np.cov(tail)
    cov_g = cov_g * SCALE_G + np.eye(2) * 1e-6
    mu_g = (1 - LAMBDA_MU) * mu_g + LAMBDA_MU * mu_f
    g_dist = multivariate_normal(mu_g, cov_g)

    rng = np.random.default_rng(1)
    F = rng.multivariate_normal(mu_f, cov_f, size=500).T
    n_main = int((1 - EPS_DEF) * 500)
    G = np.hstack([rng.multivariate_normal(mu_g, cov_g, size=n_main).T,
                   rng.multivariate_normal(mu_f, cov_f, size=500 - n_main).T])

    pts = G.T
    w = f_dist.pdf(pts) / ((1 - EPS_DEF) * g_dist.pdf(pts) + EPS_DEF * f_dist.pdf(pts))
    return mu_f, mu_g, f_dist, g_dist, F, G, w


def grid(F, G):
    pad = 0.06
    a = np.r_[F[0], G[0]]
    b = np.r_[F[1], G[1]]
    xs = np.linspace(a.min() - pad, a.max() + pad, 220)
    ys = np.linspace(b.min() - pad, b.max() + pad, 220)
    return np.meshgrid(xs, ys)


def main():
    mu_f, mu_g, f_dist, g_dist, F, G, w = build()
    wn = w / w.sum()                                  # normalized, as in the original
    mu_is = (G * w).sum(axis=1) / w.sum()

    XX, YY = grid(F, G)
    P = np.dstack([XX, YY])
    Zf, Zg = f_dist.pdf(P), g_dist.pdf(P)
    Zw = gaussian_kde(G, weights=w)(
        np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharex=True, sharey=True)
    hF = (F[0] >= A_THR) & (F[1] >= B_THR)

    ax = axes[0]
    ax.scatter(F[0], F[1], s=16, color="#5b7fd4", alpha=0.45, label="$a_f, b_f$")
    ax.scatter(G[0], G[1], s=16, color="#e2645c", alpha=0.45, label="$a_g, b_g$")
    ax.scatter(F[0][hF], F[1][hF], s=20, color="#2b2f55", alpha=0.85,
               label="$a_f, b_f$ failure samples")
    ax.contour(XX, YY, Zf, levels=8, colors="blue", linewidths=1.0)
    ax.contour(XX, YY, Zg, levels=8, colors="red", linewidths=1.0, linestyles=":")
    ax.axvline(A_THR, color="k", ls="--", lw=1.1)
    ax.axhline(B_THR, color="k", ls="--", lw=1.1, label="failure lower bounds")
    ax.plot(*mu_f, "X", ms=13, color="blue", mec="k", mew=0.8, label=r"$\mu_f$")
    ax.plot(*mu_g, "X", ms=13, color="red", mec="k", mew=0.8, label=r"$\mu_g$")
    ax.set_title("A  —  target $f(a,b)$ and proposal $g(a,b)$, unweighted", fontsize=11,
                 loc="left")
    ax.legend(fontsize=8.5, loc="lower left", ncol=2)

    ax = axes[1]
    sc = ax.scatter(G[0], G[1], c=wn, cmap="Reds", s=26, edgecolors="0.3",
                    linewidths=0.4, label="$a_g, b_g$ (colored by weight)")
    ax.contour(XX, YY, Zf, levels=8, colors="blue", linewidths=0.7, alpha=0.5)
    ax.contour(XX, YY, Zg, levels=8, colors="red", linewidths=0.7, alpha=0.4,
               linestyles=":")
    ax.contour(XX, YY, Zw, levels=10, colors="purple", linewidths=1.3, linestyles="--")
    ax.plot(*mu_f, "X", ms=13, color="blue", mec="k", mew=0.8)
    ax.plot(*mu_g, "X", ms=13, color="red", mec="k", mew=0.8)
    ax.plot(*mu_is, "X", ms=14, color="purple", mec="k", mew=0.9)
    ax.set_title("B  —  the weighted proposal $g_w(a,b)$ recovers the target",
                 fontsize=11, loc="left")

    handles = [plt.Line2D([], [], ls="--", color="purple", lw=1.3,
                          label="$g_w(a,b)$"),
               plt.Line2D([], [], ls="none", marker="o", mfc="#e2645c", mec="0.3",
                          label="$a_g, b_g$ (colored by weight)"),
               plt.Line2D([], [], ls="none", marker="X", color="purple", mec="k",
                          ms=11, label=r"$\mu_{IS}$")]
    ax.legend(handles=handles, fontsize=9, loc="lower left")

    cb = fig.colorbar(sc, ax=axes, shrink=0.9, pad=0.015)
    cb.set_label("importance weight (normalized)", fontsize=10)
    for ax in axes:
        ax.set_xlabel("a", fontsize=11)
    axes[0].set_ylabel("b", fontsize=11)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")
    print(f"  mu_f = ({mu_f[0]:.3f}, {mu_f[1]:.3f})   "
          f"mu_g = ({mu_g[0]:.3f}, {mu_g[1]:.3f})   "
          f"mu_IS = ({mu_is[0]:.3f}, {mu_is[1]:.3f})")
    print(f"  normalized weights: max {wn.max():.4f}, mean {wn.mean():.4f}")


if __name__ == "__main__":
    main()
