"""The pooled batch is stratified, not a random draw from the mixture. How much does it matter?

CLAIMS_AUDIT finding 8. The Methodology said "the pooled draws are independent under the
mixture, so the unnormalized estimator has variance Var[w*h]/n exactly". The L prior draws
and the L_IS proposal draws are taken with their counts fixed in advance, which is the
deterministic mixture of Owen and Zhou (2000) rather than an i.i.d. draw from
g' = alpha f + (1-alpha) g. Consistency is untouched, since g' is still the sampling density
of every weight. The variance is not Var[w*h]/n.

With fixed counts the estimator is stratified:

    Var(p_hat) = [alpha^2 Var_f(wh) / L] + [(1-alpha)^2 Var_g(wh) / L_IS]
               = [alpha Var_f(wh) + (1-alpha) Var_g(wh)] / n          (proportional allocation)

while the i.i.d. mixture variance is Var_mix(wh)/n, and Var_mix decomposes into that same
within-batch average plus a between-batch term alpha(1-alpha)(mu_f - mu_g)^2. So the i.i.d.
formula is the larger of the two by exactly the between-batch term, and the paper's pooled
sample variance estimates the larger one. The reported interval is conservative.

Reads only the released 300-realization batch and the two stored kernels. No new simulations.
Writes stress_test_results/t10_mixture_variance.csv, which `tools.check_math` then checks.

Usage:  cd notebooks && ../.venv/bin/python mixture_variance.py
"""

import pickle

import numpy as np
import revision_tools as RT

ALPHA = 0.5                      # the case study's defensive mixture, g' = 0.5 f + 0.5 g


def main():
    root = RT.find_repo_root()
    is_dir = root / "data" / "Inputs_for_Final_Script_after_IS_Simulation"
    nm_dir = root / "data" / "Inputs_for_Final_Script_after_Naive_Simulation"

    with open(is_dir / "f_m_Inputs_for_Final_Script_after_IS_Simulation.pkl", "rb") as fh:
        f_m = pickle.load(fh)
    with open(is_dir / "g_m_Inputs_for_Final_Script_after_IS_Simulation.pkl", "rb") as fh:
        g_m = pickle.load(fh)

    # the prior batch's sensitive scores are the points f(m) was fitted on
    S_prior = np.asarray(f_m.data)
    S_prop = np.load(is_dir / "RS_failure_sensitive_scores.npy")
    h_prior = np.load(nm_dir / "h_1_models_leaking.npy").ravel()
    h_prop = np.load(is_dir / "h_1_models_leaking_IS.npy").ravel()

    def w_of(x):
        fe = f_m.pdf(np.atleast_2d(x))
        ge = g_m.pdf(np.atleast_2d(x))
        return fe / (ALPHA * fe + (1 - ALPHA) * ge)

    xf = w_of(S_prior) * h_prior[:len(S_prior)]
    xg = w_of(S_prop) * h_prop[:len(S_prop)]
    L, L_IS = len(xf), len(xg)
    n = L + L_IS

    mu_f, mu_g = xf.mean(), xg.mean()
    var_f, var_g = xf.var(ddof=1), xg.var(ddof=1)
    pooled = np.concatenate([xf, xg])
    var_pooled = pooled.var(ddof=1)

    se_iid = (var_pooled / n) ** 0.5
    var_strat = (ALPHA ** 2) * var_f / L + ((1 - ALPHA) ** 2) * var_g / L_IS
    se_strat = var_strat ** 0.5
    between = ALPHA * (1 - ALPHA) * (mu_f - mu_g) ** 2

    print(f"  L = {L}, L_IS = {L_IS}, alpha = {ALPHA}")
    print(f"  mean(w) prior {w_of(S_prior).mean():.4f}   proposal "
          f"{w_of(S_prop).mean():.4f}   pooled {w_of(np.vstack([S_prior, S_prop])).mean():.4f}")
    print(f"  unnormalized estimate       {pooled.mean():.5f}")
    print(f"  Var(w h), pooled sample     {var_pooled:.6f}   (the paper prints 0.010345)")
    print(f"  mu_f {mu_f:.5f}   mu_g {mu_g:.5f}   between-batch term {between:.6f}")
    print(f"  SE, i.i.d. mixture formula  {se_iid:.5f}")
    print(f"  SE, fixed counts            {se_strat:.5f}")
    print(f"  the reported SE is conservative by {100 * (se_iid / se_strat - 1):.1f} percent")
    print(f"  identity check: within + between = {(ALPHA * var_f + (1 - ALPHA) * var_g + between):.6f}"
          f"  against the pooled variance {var_pooled:.6f}")

    out = root / "notebooks" / "stress_test_results" / "t10_mixture_variance.csv"
    with open(out, "w") as fh:
        fh.write("quantity,value\n")
        for k, v in (("L", L), ("L_IS", L_IS), ("alpha", ALPHA),
                     ("mu_f", mu_f), ("mu_g", mu_g),
                     ("var_f", var_f), ("var_g", var_g),
                     ("var_pooled", var_pooled), ("between", between),
                     ("se_iid", se_iid), ("se_stratified", se_strat)):
            fh.write(f"{k},{float(v)!r}\n")   # never numpy repr: it is not parseable
    print(f"\n  wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
