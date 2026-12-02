"""Does the no-false-certificate claim survive the one-sided Cantelli multiplier?

Run:  .venv/bin/python notebooks/cantelli_margin.py
Recorded in docs/round2/MATH_STRESS_TEST.md section 2.3.

Reruns the t9 margin test (notebooks/stress_tests.py:337) with kappa = 1/sqrt(delta)
(as published) and with kappa = sqrt(1/delta - 1) (Cantelli). Both the certified budget
and the band move with kappa, so they have to move together.
"""
import sys
import numpy as np

sys.path.insert(0, "notebooks")
import stress_tests as st

P_RISK = st.P_RISK
KS = {"Chebyshev 1/sqrt(d) = 4.4721": 1.0 / np.sqrt(st.DELTA),
      "Cantelli sqrt(1/d-1) = 4.3589": np.sqrt(1.0 / st.DELTA - 1.0)}

pool_h1, _, _, eval_idx, z, rows = st.ctx()
he = pool_h1[eval_idx]
p_true = float(he.mean())
R = 200

for name, K in KS.items():
    rng = np.random.default_rng(99)
    margins, costs, nbad, ncfg = [], {100: [], 300: [], 500: []}, 0, 0
    for lab, row in rows.items():
        k, p_is = row["k"], row["p_is"]
        w, r = z[f"w_{lab}"], z[f"r_{lab}"]
        var_is = float(np.mean(he * w) - p_true ** 2)
        if p_is >= P_RISK:
            continue
        n_cert = K ** 2 * var_is / (P_RISK - p_is) ** 2
        n = int(np.ceil(n_cert))
        ncfg += 1
        if k in costs:
            costs[k].append(n_cert + k)
        half = K * np.sqrt(var_is / n)
        for _ in range(R):
            dr = rng.choice(len(eval_idx), size=n, replace=True, p=r)
            ph = np.sum(w[dr] * he[dr]) / np.sum(w[dr])
            m = ph + half - p_true
            margins.append(m)
            if m < 0:
                nbad += 1
    m = np.array(margins)
    nn = K ** 2 * p_true * (1 - p_true) / (P_RISK - p_true) ** 2
    print(f"\n{name}")
    print(f"  naive requirement            {nn:8.0f}")
    for k in (100, 300, 500):
        c = costs[k]
        print(f"  L0={k}: median cost {np.median(c):7.0f}  ratio {nn/np.median(c):5.2f}  "
              f"({len(c)} certify)")
    print(f"  {len(m):,} events over {ncfg} configurations")
    print(f"  false-safety certificates    {nbad}")
    print(f"  closest approach             {m.min():+.4f}")
    print(f"  median margin                {np.median(m):+.4f}")
