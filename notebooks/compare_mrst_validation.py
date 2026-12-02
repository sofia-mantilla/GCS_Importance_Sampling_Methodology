"""
compare_mrst_validation.py — Test 9 close-out: compare fresh MRST outcomes to the pool truth.

After running MRST on mrst_validation/<seed>/proposal_samples.mat, place in each folder:
  vol.npy     (M, 5)   — trapping-partition volumes per run (same layout as the paper's vol.npy)
  totVol.npy  (M,) or (M, 1) — total injected volume per run
(or edit load_outputs() if your outputs land as per-run .mat files — matv5.py can read them).

Prints, per validated seed:
  * fresh SNIS estimate p_hat with a bootstrap 95% CI,
  * the pool reference p ~ 0.0287 and whether the CI covers it,
  * realized ESS and the weight-sanity identity mean(w) ~ 1,
plus the pooled all-seeds estimate. Pure numpy.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
VDIR = HERE / "mrst_validation"
LEAK_THR = 0.001                    # confirmed criterion: (totVol - sum(vol))/totVol > 0.001
P_REF = None                        # filled from the pool below


def load_outputs(d: Path):
    vol = np.load(d / "vol.npy")
    tot = np.load(d / "totVol.npy").reshape(-1)
    idx = (np.load(d / "present_idx.npy") if (d / "present_idx.npy").exists()
           else np.arange(len(tot)))                 # missing runs -> dropped, not zeroed
    vol, tot = vol[idx], tot[idx]
    leak_frac = (tot - vol.sum(axis=1)) / tot
    return (leak_frac > LEAK_THR).astype(float), idx


def snis_ci(w, h, n_boot=10000, seed=0):
    p = float(np.sum(w * h) / np.sum(w))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(w), (n_boot, len(w)))
    boots = np.sum(w[idx] * h[idx], axis=1) / np.sum(w[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return p, float(lo), float(hi)


def main():
    global P_REF
    pool_h1 = np.load(HERE.parent / "data" / "real_paper_data" / "pool_empirical"
                      / "pool_h1_full.npy")
    P_REF = float(pool_h1.mean())
    print(f"pool reference p = {P_REF:.4f}  ({int(pool_h1.sum())}/{len(pool_h1)})\n")
    all_w, all_h = [], []
    for d in sorted(VDIR.iterdir()):
        if not (d / "weights.npy").exists():
            continue
        if not (d / "vol.npy").exists():
            print(f"{d.name}: MRST outputs not found yet — skipping"); continue
        man = json.load(open(d / "manifest.json"))
        w = np.load(d / "weights.npy"); h, idx = load_outputs(d)
        w = w[idx]                                   # align weights with present runs
        note = "" if len(idx) == man["M"] else f" | ⚠ {man['M'] - len(idx)} run(s) missing"
        p, lo, hi = snis_ci(w, h)
        ess = w.sum() ** 2 / (w ** 2).sum()
        cover = "COVERS" if lo <= P_REF <= hi else "MISSES"
        print(f"{d.name}: fresh p_IS = {p:.4f}  [{lo:.4f}, {hi:.4f}]  {cover} pool p | "
              f"failures {int(h.sum())}/{len(h)} | ESS {ess:.0f}/{len(w)} | "
              f"mean(w) {w.mean():.2f} (want ~1) | seed-study p_IS was "
              f"{man['csv_p_is']:.4f}{note}")
        all_w.append(w); all_h.append(h)
    if all_w:
        w = np.concatenate(all_w); h = np.concatenate(all_h)
        p, lo, hi = snis_ci(w, h)
        print(f"\nALL SEEDS POOLED: p_IS = {p:.4f}  [{lo:.4f}, {hi:.4f}]  "
              f"({'COVERS' if lo <= P_REF <= hi else 'MISSES'} pool p)")
        print("If the CIs cover the pool reference, the end-to-end pipeline (proposal ->"
              " reconstruction -> MRST -> weights) is validated on fresh simulations.")

if __name__ == "__main__":
    main()
