"""
make_certification_figure.py — "Certification probability vs budget" (replacement for the
retired Fig-4 logic). For each total simulation budget B (pilot INCLUDED), the fraction of
random pilots whose Chebyshev certificate is decisive by B under the paper's rule
(upper band < p_risk = 0.04, delta = 0.05). Pure numpy + matplotlib; reads t9's CSV.

Honesty conventions (stated in the caption):
* IS curves: per-seed projection k + n_cert(seed p_hat, seed variance); seeds that failed to
  start (k=100: 9/25) or whose p_hat >= p_risk count as NEVER certifying -> curves plateau.
* Naive lines: analytic cost at the TRUE p (favorable to naive, i.e., conservative for IS).
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures" / "certification_vs_budget.png"
P_RISK, DELTA = 0.04, 0.05
Z95 = 1.959963984540054

rows = list(csv.DictReader(open(HERE / "stress_test_results" / "t9_certification.csv")))
pool_h1 = np.load(HERE.parent / "data/real_paper_data/pool_empirical/pool_h1_full.npy")
# t9 uses the eval-subset mean; recompute to match
eval_idx = np.random.default_rng(0).choice(len(pool_h1), size=3000, replace=False)
p_true = float(pool_h1[eval_idx].mean())
n_naive_cheb = (1 / DELTA) * p_true * (1 - p_true) / (P_RISK - p_true) ** 2
n_naive_clt = Z95**2 * p_true * (1 - p_true) / (P_RISK - p_true) ** 2

N_SEEDS = 25   # denominator per batch size (failed-to-start seeds count as never certifying)
budgets = np.logspace(np.log10(100), np.log10(40000), 400)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
colors = {100: "#c44e52", 300: "#4c72b0", 500: "#55a868"}
for k in (100, 300, 500):
    costs = [float(r["n_cert_incl_pilot"]) for r in rows
             if int(r["k"]) == k and r["label"] != "paper" and r["n_cert_incl_pilot"]
             and np.isfinite(float(r["n_cert_incl_pilot"]))]
    frac = [(np.array(costs) <= b).sum() / N_SEEDS for b in budgets]
    ax.plot(budgets, frac, color=colors[k], lw=2,
            label=f"IS, initial batch L={k}  (plateau {len(costs)}/{N_SEEDS})")
ax.axvline(n_naive_cheb, color="0.2", ls="--", lw=1.5)
ax.axvline(n_naive_clt, color="0.2", ls=":", lw=1.5)
ax.text(n_naive_cheb * 1.05, 0.06, f"naïve MC, Chebyshev\n({n_naive_cheb:.0f} runs)",
        fontsize=8.5, color="0.2")
ax.text(n_naive_clt * 1.05, 0.55, f"naïve MC,\nWilson/CLT\n({n_naive_clt:.0f} runs)",
        fontsize=8.5, color="0.2")
ax.set_xscale("log")
ax.set_xlabel("Total forward simulations (initial batch included)")
ax.set_ylabel(f"Fraction of 25 random initial batches whose upper\nChebyshev bound has crossed p_risk = {P_RISK}")
ax.set_ylim(0, 1.02)
ax.legend(loc="upper left", fontsize=9, frameon=False)
ax.set_title("When does the upper confidence bound cross p_risk?", fontsize=11)
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print(f"saved {OUT}")
print(f"p_true={p_true:.4f}, naive Chebyshev {n_naive_cheb:.0f}, Wilson {n_naive_clt:.0f}")
