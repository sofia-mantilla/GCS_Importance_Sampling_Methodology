"""
make_validation_fig4.py — replicate the Fig4_corrected.png design (TESTS_LOG H2 /
CORRECTED-notebook cells 20+23) for each fresh-MRST validation case (T9-RUN).

Per case the chain is:
  l = 1..k        the pilot batch (naive, pool outcomes)              [dark navy]
  l = k+1..k+M    the FRESH MRST IS batch (draws from g' = .5f+.5g)   [purple fork]
  l > k+M         naive MC continues (shuffled pool, pilot excluded)  [purple keeps
                                                                       absorbing them]
plus an independent naive-only chain (pilot + shuffled rest)          [light blue].

Estimator: multiple importance sampling with the balance heuristic at the ACTUAL
running sample shares. Since the fresh draws come from the mixture g' = 0.5f + 0.5g,
the pooled density at prefix l with nf f-draws and ng g'-draws is
    q_l = ((nf + 0.5*ng)/l) * f + (0.5*ng/l) * g,
and w = f/q_l  (reduces to w=1 while the chain is all-naive -> single continuous
line through the pilot, forking at l=k, exactly like Fig4_corrected).

SE: self-normalized-IS delta method sqrt(sum w^2 (h-p)^2)/sum w (validated honest vs
bootstrap in TESTS_LOG H1, ratio 1.00-1.14). Naive SE: sqrt(p(1-p)/l).
Crossing rule (seed-study / H2 convention): k_c * SE <= eps * p_hat with
k_c = 1/sqrt(delta) (Chebyshev, delta=.05), eps=0.4, evaluated for l >= k+10.
Green dashed lines: (1 +/- eps) * final naive p_hat (the tolerance band of the image).

f and g are the product-Gaussian KDEs in the 7-D standardized sensitive-PC space,
rebuilt per case exactly as in mrst_validation_prep.py (same mu/sd/bw conventions).

Pure numpy + matplotlib. Outputs figures/validation/fig4_style_<tag>.png + _grid.png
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
P_RISK, DELTA, EPS = 0.04, 0.05, 0.4
KC = 1 / np.sqrt(DELTA)
LEAK_THR = 0.001
L_MAX = 6000                       # cap on chain length (naive crossing ~4.5k at pool p)
ORDER = ["paper", "worst", "p25", "median", "p75", "nocert"]

def kde_pdf(x, data, bw, chunk=500):
    out = np.empty(len(x))
    for a in range(0, len(x), chunk):
        z = (x[a:a+chunk, None, :] - data[None, :, :]) / bw
        out[a:a+chunk] = np.prod(np.exp(-0.5 * z**2) / (np.sqrt(2*np.pi) * bw),
                                 axis=2).mean(axis=1)
    return out

def normal_ref_bw(d):
    n, dim = d.shape
    return 1.06 * d.std(axis=0, ddof=1) * n ** (-1.0 / (dim + 4))

def build_case(tag, pool_scores, pool_h1):
    d = VDIR / tag
    man = json.load(open(d / "manifest.json"))
    sc = np.load(d / "scores.npz")
    pilot_idx, sens, mu, sd = sc["pilot_idx"], sc["sens"], sc["mu"], sc["sd"]
    k = len(pilot_idx)
    h_pilot = pool_h1[pilot_idx].astype(float)
    # KDEs exactly as in prep
    fz = (pool_scores[pilot_idx][:, sens] - mu) / sd
    gz = fz[h_pilot == 1]
    bw = normal_ref_bw(fz)
    # fresh batch
    idx = np.load(d / "present_idx.npy")
    z = sc["z"][idx]
    vol = np.load(d / "vol.npy")[idx]; tot = np.load(d / "totVol.npy")[idx]
    h_fresh = ((tot - vol.sum(1)) / tot > LEAK_THR).astype(float)
    # combined chain: pilot | fresh IS batch — the purple line STOPS at the last IS sample
    X = np.vstack([fz, z])
    h = np.concatenate([h_pilot, h_fresh])
    is_gp = np.zeros(len(X)); is_gp[k:] = 1.0                # 1 = drawn from g'
    fX = kde_pdf(X, fz, bw); gX = kde_pdf(X, gz, bw)
    # naive-only chain: pilot then shuffled rest of the pool
    rest = np.setdiff1d(np.arange(len(pool_h1)), pilot_idx)
    rest = rest[np.random.default_rng(int(man["seed"]) + 7).permutation(len(rest))]
    h_naive = np.concatenate([h_pilot, pool_h1[rest].astype(float)])[:L_MAX]
    return man, k, X, h, is_gp, fX, gX, h_naive, len(z)

def combined_running(h, is_gp, fX, gX, k):
    L = len(h)
    p = np.empty(L); se = np.empty(L)
    cum_g = np.cumsum(is_gp)
    for l in range(1, L + 1):
        ng = cum_g[l-1]; nf = l - ng
        q = ((nf + 0.5 * ng) / l) * fX[:l] + (0.5 * ng / l) * gX[:l]
        w = fX[:l] / q
        sw = w.sum()
        ph = np.sum(w * h[:l]) / sw
        p[l-1] = ph
        se[l-1] = np.sqrt(max(np.sum(w**2 * (h[:l] - ph)**2), 0)) / sw
    return p, se

def naive_running(h):
    l = np.arange(1, len(h) + 1)
    p = np.cumsum(h) / l
    se = np.sqrt(np.clip(p * (1 - p), 1e-12, None) / l)
    return p, se

def crossing(p, se, start):
    l = np.arange(1, len(p) + 1)
    ok = (l >= start) & (KC * se <= EPS * np.clip(p, 1e-9, None))
    hit = np.nonzero(ok)[0]
    return int(l[hit[0]]) if len(hit) else None

def draw(ax, tag, man, k, M, pc, sec, pn, sen, full=True):
    lc = np.arange(1, len(pc) + 1); ln = np.arange(1, len(pn) + 1)
    p_ref = pn[-1]
    n_cross = crossing(pn, sen, k + 10)
    # variance-equivalent naive size of the combined estimate at its last IS sample:
    # the l at which naive SE sqrt(p(1-p)/l) equals the combined delta-method SE
    n_eq = int(round(pc[-1] * (1 - pc[-1]) / max(sec[-1] ** 2, 1e-12)))
    ax.plot(ln[:k], pn[:k], color="#1a3a5c", lw=2.0, label=f"Initial naive batch (first {k})")
    ax.plot(ln[k-1:], pn[k-1:], color="#4b8fd4", lw=1.2,
            label=r"$\hat{p}_{\rm Naive\ MC}$ (continues)")
    ax.fill_between(ln[k-1:], np.clip(pn[k-1:] - KC*sen[k-1:], 0, None),
                    pn[k-1:] + KC*sen[k-1:], color="#4b8fd4", alpha=0.13)
    ax.plot(lc[k-1:], pc[k-1:], color="#8e1f6b", lw=2.2,
            label=r"$\hat{p}_{\rm Combined\ naive+IS}$" + f" (fresh MRST, M={M})")
    ax.fill_between(lc[k-1:], np.clip(pc[k-1:] - KC*sec[k-1:], 0, None),
                    pc[k-1:] + KC*sec[k-1:], color="#8e1f6b", alpha=0.25)
    ax.plot([lc[-1]], [pc[-1]], "o", color="#8e1f6b", ms=5)
    for y in ((1 + EPS) * p_ref, (1 - EPS) * p_ref):
        ax.axhline(y, color="green", ls="--", lw=1.2)
    ax.plot([], [], color="green", ls="--", lw=1.2,
            label=rf"$(1\pm\varepsilon)\hat{{p}}$ tolerance band ($\varepsilon$={EPS})")
    ax.axvline(n_eq, color="#5b0e57", ls="-.", lw=1.6,
               label=f"Combined at l={lc[-1]} ≈ naive at l≈{n_eq}")
    if n_cross:
        ax.axvline(n_cross, color="#2e6fbd", ls="-.", lw=1.6,
                   label=f"Naive reaches tolerance: l≈{n_cross}")
    sp = n_eq / lc[-1]
    ax.set_title(f"{tag} ({man['label']}) — {lc[-1]} sims carry the information of "
                 f"≈{n_eq} naive ({sp:.1f}×)", fontsize=10 if full else 9)
    ax.set_xlim(0, (n_cross or len(pn)) * 1.12); ax.set_ylim(0, 0.08)
    ax.set_xlabel("Sample index (l)"); ax.set_ylabel(r"Running mean $CO_2$ leakage probability")
    ax.grid(alpha=0.25)
    if full:
        ax.legend(fontsize=8, loc="upper right")
    return sp

def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    pool_scores = np.load(HERE / "pool_scores_275.npy")
    pool_h1 = np.load(HERE.parent / "data" / "real_paper_data" / "pool_empirical"
                      / "pool_h1_full.npy")
    results, cache = {}, {}
    for tag in ORDER:
        if not (VDIR / tag).is_dir():
            continue
        man, k, X, h, is_gp, fX, gX, h_naive, M = build_case(tag, pool_scores, pool_h1)
        pc, sec = combined_running(h, is_gp, fX, gX, k)
        pn, sen = naive_running(h_naive)
        cache[tag] = (man, k, M, pc, sec, pn, sen)
        fig, ax = plt.subplots(figsize=(12, 5.2))
        sp = draw(ax, tag, man, k, M, pc, sec, pn, sen)
        results[tag] = sp
        fig.suptitle("Fresh-MRST validation — combined naive+IS vs naive MC "
                     "(Chebyshev, seed-study criterion)", fontsize=11, y=0.99)
        fig.tight_layout()
        fig.savefig(FIGDIR / f"fig4_style_{tag}.png", dpi=150); plt.close(fig)
        print(f"{tag}: speedup {sp if sp else 'n/a'} -> fig4_style_{tag}.png")
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8), sharey=True)
    for ax, tag in zip(axes.ravel(), ORDER):
        if tag in cache:
            draw(ax, tag, *cache[tag], full=False)
            ax.legend(fontsize=6.5, loc="upper right")
    fig.suptitle("Fresh-MRST validation, all six seeds — combined naive+IS (purple) vs "
                 "naive MC (blue), Chebyshev bands, tolerance crossing", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig4_style_grid.png", dpi=150)
    print("wrote fig4_style_grid.png")
    print({t: (f"{s:.2f}x" if s and np.isfinite(s) else "n/a") for t, s in results.items()})

if __name__ == "__main__":
    main()
