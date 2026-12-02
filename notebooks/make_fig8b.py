"""Rebuild Fig. 8b under the consolidated p_risk certification rule.

The submitted Fig. 8b is correct under its own stated convention: the seed-study
Chebyshev criterion at eps = 0.4 with a bootstrap variance, which gives n* = 4,241
for naive MC and 1,415 for the combined estimator (provenance in TESTS_LOG.md entry
H2). Reviewer 3's item 3 asks that the paper's three coexisting accuracy conventions
be consolidated to a single one-sided bound at p_risk. This script plots what each
estimator actually did over the simulations it has, then extends the combined one by
the projection formula, drawn dashed.

**Corrected 2026-11-29. The projection now uses the variance the certificate tests.**
The rule of Eq. 19 is p_hat_n + kappa * SE_n < p_risk with SE_n the self-normalized
standard error, so continuing to sample holds n * SE_n^2 constant. That per-sample
variance is 0.011865 on the anchor batch, and the projection is n* = 4,126.

The earlier version of this script projected with Var(w*h) = 0.010345, the variance of
the UNNORMALIZED estimator, which gave n* = 3,597 and a ratio of 1.15x against the
realized naive crossing. The two differ because the self-normalized estimator centers
on p_hat and divides by the mean weight, which is 1.027 here and not 1. Mixing them
also showed on the page: the dashed projection started below the solid band it was
supposed to continue.

The paper's own Tables 2 and 3 take the unnormalized route, through `stress_tests.t9`,
which uses var_is estimated over the 3,000-member evaluation sample rather than over
the batch. For the anchor that route gives 5,622 before the pilot, because t9's
estimate 0.03368 sits closer to the threshold than the batch's 0.03242. The anchor is
not the result either way; the distribution over 67 replicates is, and it is in Fig. 8
and Tables 2 and 3.

Three budgets are marked, so no reader has to guess which is which:
  * the combined projection from its own band, n* = 4,126;
  * the naive chain's realized crossing over the 5,938 recorded runs, 4,148;
  * the naive requirement the tables print, 4,336 at the evaluation-sample rate.

Run:  .venv/bin/python notebooks/make_fig8b.py
Outputs: figures/Fig8b_redrawn.png and figures/Fig8b_redrawn_loo.png

Deterministic: no random numbers are drawn.
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "data" / "Inputs_for_Final_Script_after_IS_Simulation"
OUT = HERE.parent / "figures"

ALPHA = 0.5
DELTA = 0.05
KAPPA = 1.0 / np.sqrt(DELTA)   # 4.4721
P_RISK = 0.04
P_EVAL = 86 / 3000                         # the evaluation-sample rate
N_TABLE = round(1 / 0.05 * P_EVAL * (1 - P_EVAL) / (P_RISK - P_EVAL) ** 2)   # 4,336, as printed

C_NAIVE = "#C2410C"    # validated categorical pair, CVD dE 22.9 protan / 19.1 tritan
C_COMB = "#7B3FA0"     # the paper's existing purple for the combined estimator
INK = "#1F2933"
MUTED = "#6B7280"


def densities():
    f = pickle.load(open(INPUTS / "f_m_Inputs_for_Final_Script_after_IS_Simulation.pkl", "rb"))
    g = pickle.load(open(INPUTS / "g_m_Inputs_for_Final_Script_after_IS_Simulation.pkl", "rb"))
    pilot = np.asarray(f.data)
    proposal = np.load(INPUTS / "RS_failure_sensitive_scores.npy")
    h = np.concatenate([np.load(INPUTS / "h_1_models_leaking.npy"),
                        np.load(INPUTS / "h_1_models_leaking_IS.npy")])
    x = np.vstack([pilot, proposal])
    return f.pdf(x), g.pdf(x), h, np.asarray(f.bw), pilot


def combined_chain(fx, gx, h, loo=False):
    """Running self-normalised estimate and Chebyshev upper band over the pooled batch.

    alpha_n is the share of the first n draws that came from the prior, so the chain
    is plain naive Monte Carlo while only the pilot is available and becomes the
    defensive mixture once proposal draws enter.
    """
    n_tot = len(h)
    if loo:
        self_k = 1.0 / (np.prod(BW) * (2 * np.pi) ** (PILOT.shape[1] / 2))
        fail = np.where(h[:300] == 1)[0]
        fx = fx.copy(); gx = gx.copy()
        fx[:300] = (300 * fx[:300] - self_k) / 299
        gx[fail] = (9 * gx[fail] - self_k) / 8
    p = np.full(n_tot, np.nan)
    ub = np.full(n_tot, np.nan)
    for i in range(n_tot):
        a = min(1.0, 300.0 / (i + 1))
        w = np.ones(i + 1) if a >= 1.0 else fx[:i + 1] / (a * fx[:i + 1] + (1 - a) * gx[:i + 1])
        hh = h[:i + 1]
        sw = w.sum()
        pn = (w * hh).sum() / sw
        p[i] = pn
        ub[i] = pn + KAPPA * np.sqrt(np.sum(w ** 2 * (hh - pn) ** 2)) / sw
    # The certificate tests p_hat_n + kappa * SE_n, so the projection must continue THAT
    # band: for the self-normalized estimator n * SE_n^2 is the per-sample variance, and it
    # is constant while the weight distribution is. Var(w*h), the unnormalized variance, is
    # a different number (0.010345 against 0.011865 here) and projecting with it leaves the
    # dashed line below the solid band it continues.
    n_last = len(hh)
    var_per_sample = n_last * (ub[-1] - p[-1]) ** 2 / KAPPA ** 2
    return p, ub, var_per_sample


def projection(p_hat, var, n_from, n_max):
    """Upper band if sampling continued at the batch's own estimate and variance."""
    if p_hat >= P_RISK:
        return None, None, np.inf
    n = np.arange(n_from, n_max + 1)
    ub = p_hat + KAPPA * np.sqrt(var / n)
    n_star = KAPPA ** 2 * var / (P_RISK - p_hat) ** 2
    return n, ub, n_star


def draw(loo, path):
    fx, gx, h, _, _ = DENS
    p_c, ub_c, var_c = combined_chain(fx, gx, h, loo=loo)

    hn = np.load(INPUTS / "h_1_models_leaking_full_NMC.npy")
    n_n = np.arange(1, len(hn) + 1)
    p_n = np.cumsum(hn) / n_n
    ub_n = p_n + KAPPA * np.sqrt(p_n * (1 - p_n) / n_n)
    above = np.where(ub_n > P_RISK)[0]
    cross_n = above[-1] + 2

    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    ax.axhline(P_RISK, color=INK, lw=1.0, ls=(0, (6, 3)), zorder=2)
    ax.text(5950, P_RISK + 0.0010, r"$p_{\mathrm{risk}} = 0.04$", ha="right",
            va="bottom", fontsize=8.5, color=INK)

    # realized chains
    ax.plot(n_n[199:], ub_n[199:], color=C_NAIVE, lw=1.7, zorder=4,
            label="Naïve Monte Carlo, upper band")
    nc = np.arange(1, len(h) + 1)
    ax.plot(nc[199:], ub_c[199:], color=C_COMB, lw=1.7, zorder=5,
            label="Naïve + IS combined, upper band")

    # projections beyond the data
    pn_, ubp, nstar_c = projection(p_c[-1], var_c, 600, 6000)
    if pn_ is not None:
        ax.plot(pn_, ubp, color=C_COMB, lw=1.4, ls=(0, (2.5, 2.5)), zorder=5)

    # crossing markers, annotated to opposite sides so the leaders cannot collide
    ax.plot([cross_n], [P_RISK], "o", ms=6.5, mfc="white", mec=C_NAIVE, mew=1.8, zorder=7)
    ax.annotate(f"naïve certifies at $n$ = {cross_n:,}", (cross_n, P_RISK),
                (cross_n - 500, 0.0570), ha="right", fontsize=8.5, color=C_NAIVE,
                arrowprops=dict(arrowstyle="-", color=C_NAIVE, lw=0.9, shrinkA=0, shrinkB=4))
    if np.isfinite(nstar_c):
        ax.plot([nstar_c], [P_RISK], "o", ms=6.5, mfc="white", mec=C_COMB, mew=1.8, zorder=7)
        ax.annotate(f"combined projects to $n$ = {nstar_c:,.0f}", (nstar_c, P_RISK),
                    (nstar_c - 700, 0.0330), ha="right", fontsize=8.5, color=C_COMB,
                    arrowprops=dict(arrowstyle="-", color=C_COMB, lw=0.9, shrinkA=0, shrinkB=4))
        ax.axvline(N_TABLE, color=C_NAIVE, lw=0.8, ls=(0, (1, 2)), zorder=2)
        ax.text(N_TABLE + 70, 0.0415, f"the tables' requirement, {N_TABLE:,}", rotation=90,
                ha="left", va="bottom", fontsize=7.5, color=C_NAIVE)
        ax.text(5950, 0.0268,
                f"projected {nstar_c:,.0f} against {cross_n:,} realized "
                f"({cross_n / nstar_c:.2f}×) and {N_TABLE:,} by the rule in the tables "
                f"({N_TABLE / nstar_c:.2f}×)",
                ha="right", fontsize=8, color=INK)
    else:
        ax.annotate(f"combined estimate {p_c[-1]:.4f} exceeds "
                    r"$p_{\mathrm{risk}}$," "\nso no budget certifies on this batch",
                    (600, ub_c[-1]), (1250, 0.0315), ha="left", fontsize=8.5, color=C_COMB,
                    arrowprops=dict(arrowstyle="->", color=C_COMB, lw=0.9, shrinkB=4))

    top = 0.072 if np.isfinite(nstar_c) else 0.092
    ax.axvline(600, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.annotate("the combined estimator\nhas 600 simulations", (600, top - 0.0088),
                (1000, top - 0.0065), ha="left", va="center", fontsize=8, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=0, shrinkB=2))

    ax.set_xlim(150, 6000)
    ax.set_ylim(0.025, top)
    ax.set_xlabel("Number of forward simulations, $n$", fontsize=9.5)
    ax.set_ylabel("Leakage probability", fontsize=9.5)
    ax.tick_params(labelsize=8.5, colors=INK, length=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.8)
    ax.grid(axis="y", color=MUTED, alpha=0.18, lw=0.6)
    ax.set_axisbelow(True)
    leg = ax.legend(fontsize=8.5, frameon=False, loc="upper right", handlelength=2.2)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {path.name}: combined p={p_c[-1]:.5f} ub600={ub_c[-1]:.5f} "
          f"per-sample var={var_c:.6f} "
          f"n*={nstar_c if np.isfinite(nstar_c) else float('inf'):,.0f}; "
          f"naive crosses {cross_n:,}; the tables' requirement is {N_TABLE:,}")


if __name__ == "__main__":
    DENS = densities()
    BW, PILOT = DENS[3], DENS[4]
    draw(loo=False, path=OUT / "Fig8b_redrawn.png")
    draw(loo=True, path=OUT / "Fig8b_redrawn_loo.png")
