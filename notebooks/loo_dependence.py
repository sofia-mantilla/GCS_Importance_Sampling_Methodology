"""Leave-one-out audit of the pilot-batch dependence in the pooled IS estimator.

The nine pilot failures are kernel centres of the proposal g and are also members
of the alpha-branch of the defensive mixture, so each is evaluated at a density it
helped to build. This script recomputes the pooled estimate with each pilot point
removed from both kernel fits before its own weight is evaluated.

Run:  .venv/bin/python notebooks/loo_dependence.py

Inputs are the public arrays in data/Inputs_for_Final_Script_after_IS_Simulation/.
No forward simulations are required. Deterministic: no random numbers are drawn.
"""

import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "data" / "Inputs_for_Final_Script_after_IS_Simulation"
ALPHA = 0.5  # prior-sample share of the defensive mixture, L0/(L0 + L_IS)
KAPPA = 1.0 / np.sqrt(0.05)  # Chebyshev multiplier at delta = 0.05
P_RISK = 0.04


def load():
    f = pickle.load(open(INPUTS / "f_m_Inputs_for_Final_Script_after_IS_Simulation.pkl", "rb"))
    g = pickle.load(open(INPUTS / "g_m_Inputs_for_Final_Script_after_IS_Simulation.pkl", "rb"))
    pilot = np.asarray(f.data)                               # (300, 7) standardized scores
    proposal = np.load(INPUTS / "RS_failure_sensitive_scores.npy")  # (300, 7)
    h_pilot = np.load(INPUTS / "h_1_models_leaking.npy")
    h_prop = np.load(INPUTS / "h_1_models_leaking_IS.npy")
    return f, g, pilot, proposal, h_pilot, h_prop


def kde(x, centres, bw):
    """Product-Gaussian KDE, matching statsmodels KDEMultivariate to machine precision."""
    d = centres.shape[1]
    u = (x[:, None, :] - centres[None, :, :]) / bw
    return np.exp(-0.5 * (u ** 2).sum(-1)).sum(1) / (
        centres.shape[0] * np.prod(bw) * (2 * np.pi) ** (d / 2)
    )


def summarise(w, h, tag):
    sw = w.sum()
    p = (w * h).sum() / sw
    ess = sw ** 2 / (w ** 2).sum()
    se = np.sqrt(np.sum(w ** 2 * (h - p) ** 2)) / sw  # delta-method SNIS standard error
    print(f"{tag:<26} p_hat={p:.5f}  ESS={ess:6.1f}  SE={se:.5f}  "
          f"upper band={p + KAPPA * se:.4f}  (p_risk={P_RISK})")
    return p, ess, se


def main():
    f, g, pilot, proposal, h_pilot, h_prop = load()
    bw = np.asarray(f.bw)
    d = pilot.shape[1]
    failures = np.where(h_pilot == 1)[0]
    h = np.concatenate([h_pilot, h_prop])
    x = np.vstack([pilot, proposal])

    # self-kernel contribution of a point evaluated at its own location
    self_k = 1.0 / (np.prod(bw) * (2 * np.pi) ** (d / 2))

    fx, gx = f.pdf(x), g.pdf(x)
    f_pilot, f_prop = fx[:300], fx[300:]
    g_pilot, g_prop = gx[:300], gx[300:]

    # leave-one-out densities at the pilot points. The proposal draws are not kernel
    # centres of either density, so their weights are unchanged.
    f_loo = (300 * f_pilot - self_k) / 299
    g_loo = g_pilot.copy()
    g_loo[failures] = (9 * g_pilot[failures] - self_k) / 8

    def weights(fv, gv):
        return fv / (ALPHA * fv + (1 - ALPHA) * gv)

    print(f"self-kernel value at bw={bw[0]:.4f} in {d} dimensions: {self_k:.5f}\n")
    summarise(np.concatenate([weights(f_pilot, g_pilot), weights(f_prop, g_prop)]), h,
              "published (no LOO)")
    summarise(np.concatenate([weights(f_pilot, g_loo), weights(f_prop, g_prop)]), h,
              "LOO on g only")
    summarise(np.concatenate([weights(f_loo, g_pilot), weights(f_prop, g_prop)]), h,
              "LOO on f only")
    p_loo, _, _ = summarise(
        np.concatenate([weights(f_loo, g_loo), weights(f_prop, g_prop)]), h,
        "LOO on both (reported)")

    share = self_k / 9 / g_pilot[failures]
    print(f"\nshare of g supplied by a failure's own kernel at its own location:")
    print(f"  min {share.min():.3f}  median {np.median(share):.3f}  max {share.max():.3f}")

    centres = pilot[failures]
    dist = np.sqrt(((centres[:, None, :] - centres[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    nn = dist.min(1) / bw[0]
    print(f"nearest-neighbour distance among the nine failures, in bandwidths: "
          f"min {nn.min():.2f}  median {np.median(nn):.2f}  max {nn.max():.2f}")
    print(f"\nrelative change in the pooled estimate: {p_loo / 0.032417 - 1:+.1%}")


if __name__ == "__main__":
    main()
