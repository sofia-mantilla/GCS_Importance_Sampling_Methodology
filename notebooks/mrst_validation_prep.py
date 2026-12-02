"""
mrst_validation_prep.py — Test 9 prep: fresh end-to-end MRST validation of the IS estimate.

RUN THIS ON YOUR MAC (needs the .venv: sklearn + scipy, and the Google Drive pool fields).
It does NOT need MRST — it only PREPARES the inputs. Workflow:

  1. python mrst_validation_prep.py            -> writes mrst_validation/<tag>/ with
       - top_surfacesUQ.mat (var `top_surfaces`, 19136 x M) and porosityUQ.mat
         (var `porosity`, 108470 x M) — the exact files/variable names
         runC02simcluster_v4_2025.m loads, verified 2026-07-09 — plus a copy of
         t_cell_erase_case_14_v3_real_feb2023.mat.
       - weights.npy, scores.npz, manifest.json (everything needed to close the loop)
  2. Upload each <tag> folder to OAK input_data/is_val_2026_<tag>/ and run MRST on
     Sherlock (sbatch scripts in ../sherlock_scripts/).
  3. Drop the outputs (vol.npy (M,5), totVol.npy (M,1) — or per-run .mat) into the same
     folder and run:  python compare_mrst_validation.py

Design choices (mirror seed_study.py exactly):
  * Seeds validated (stress-test-driven, TESTS_LOG §J): the paper anchor (Editor's
    single-run objection) + the WORST / P25 / MEDIAN / P75 k=300 seeds (the quotable
    claim is the distribution, so validate its floor, flanks, and centre) + one J9
    "cannot-certify" seed with p_is >= p_risk (fresh runs should show the false alarm
    self-correcting — answers the circularity critique head-on).
  * Proposal g' = 0.5 f + 0.5 g (balance heuristic, alpha = sample share, not tuned).
  * New realization = fresh sensitive-PC scores from g' (KDE smoothing kernel) + the
    non-sensitive PC scores of a randomly drawn pool member (Task-6 independence argument),
    inverse-PCA'd back to full fields.
  * Weights use the exact same product-Gaussian KDE as seed_study.kde_pdf, evaluated at the
    SAMPLED scores (i.e., the corrected computation — never pdf-at-training-points).

M = 50 runs per seed (150 total) is the default: enough for a Wilson interval on ~3% to be
informative, small enough to be a realistic cluster ask. Change M below if needed.
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np

import revision_tools as RT
import seed_study as SS                      # reuse kde_pdf / normal_ref_bw / config

ROOT = RT.find_repo_root()
HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "mrst_validation"
M = 50                                        # fresh MRST runs per validated seed
ALPHA = SS.ALPHA                              # 0.5
RNG = np.random.default_rng(2026)
P_RISK = 0.04                                 # certification threshold (Eq. 19)
# grid mask shipped with every campaign — copied into each new case folder
T_CELL_SRC = Path("/Users/sofiamantillasalas/Library/CloudStorage/OneDrive-Stanford"
                  "/Research_Stanford/Research_files/Sherlock/transmit_sync/mrst_ccs"
                  "/struct_phi_case_1/input_data/prior_334_every_3_cluster_2025_v3"
                  "/t_cell_erase_case_14_v3_real_feb2023.mat")

# --------------------------------------------------------------------------- pick the seeds
def pick_seeds():
    """Stress-test-driven seed set (TESTS_LOG §J). Returns [(tag, csv_row), ...]:
      paper  — the published anchor (Editor's single-run objection)
      worst  — distribution floor (bounds the damage)
      p25/median/p75 — flanks + centre (the distribution IS the quotable claim)
      nocert — highest-p_is J9 'cannot certify' seed (p_is >= P_RISK): fresh runs
               should show the false alarm self-correcting (circularity critique)
    Duplicate seeds are dropped (keeps the first tag that claimed the seed)."""
    import pandas as pd
    df = pd.read_csv(HERE / "seed_study_results.csv")
    ok = (df[(df.status == "ok") & (df.k == 300) & (df.label != "paper")]
          .sort_values("speedup").reset_index(drop=True))
    n = len(ok)
    picks = [("paper", df[df.label == "paper"].iloc[0]),
             ("worst", ok.iloc[0]),
             ("p25", ok.iloc[n // 4]),
             ("median", ok.iloc[n // 2]),
             ("p75", ok.iloc[(3 * n) // 4])]
    nc = ok[ok.p_is >= P_RISK]
    if len(nc):
        picks.append(("nocert", nc.sort_values("p_is").iloc[-1]))
    seen, out = set(), []
    for tag, row in picks:
        if int(row.seed) in seen:
            print(f"pick_seeds: '{tag}' duplicates seed {int(row.seed)} — skipped")
            continue
        seen.add(int(row.seed)); out.append((tag, row))
    return out

# --------------------------------------------------------------------------- layout check
def check_layout():
    """Field-flattening convention check BEFORE writing any .mat: a naive-300 input
    column must equal the pool surface field C-order-flattened at its mapped pool
    position (PROVENANCE verified this byte-level; re-verify on this machine)."""
    naive = np.load(ROOT / "data" / "real_paper_data" / "naive_300" / "surfaces.npy",
                    mmap_mode="r")                                  # (19136, 300)
    pos0 = np.load(ROOT / "data" / "real_paper_data" / "pool_empirical"
                   / "paper_batch_pool_pos0.npy")                   # (300,), -1 = unmapped
    surf = np.load(SS.POOL_SURF, mmap_mode="r")                     # (9993, 184, 104)
    col = int(np.argmax(pos0 >= 0))                                 # first mapped column
    j = int(pos0[col])
    ok = np.allclose(np.asarray(surf[j]).reshape(-1), np.asarray(naive[:, col]))
    print(f"layout check (pool member {j} vs naive column {col}): "
          f"{'OK' if ok else 'FAILED'}")
    assert ok, "Flattening convention mismatch — fix before writing .mat files."

# --------------------------------------------------------------------------- PCA (invertible)
def fit_pcas():
    """Refit the pool PCAs with seed_study's exact settings, keep components for inversion.
    Verifies the scores against the cached pool_scores_275.npy before proceeding."""
    from sklearn.decomposition import PCA
    surf = np.load(SS.POOL_SURF, mmap_mode="r")
    N = surf.shape[0]
    Xs = np.asarray(surf).reshape(N, -1)                          # (N, 19136) C-order
    ps = PCA(n_components=SS.N_SURF_PC, svd_solver="randomized", random_state=0).fit(Xs)
    phi = np.load(SS.POOL_PHI, mmap_mode="r")                     # (108470, N)
    Xp = np.asarray(phi).T                                        # (N, 108470)
    pp = PCA(n_components=SS.N_PHI_PC, svd_solver="randomized", random_state=0).fit(Xp)
    scores = np.hstack([ps.transform(Xs), pp.transform(Xp)])
    cached = np.load(HERE / "pool_scores_275.npy")
    err = np.abs(scores - cached).max() / np.abs(cached).max()
    print(f"PCA refit check: max rel deviation vs cached scores = {err:.2e}")
    assert err < 1e-3, "PCA refit does not reproduce cached scores — do not proceed."
    return ps, pp, cached, N

# --------------------------------------------------------------------------- proposal sampling
def sample_proposal(row, pool_scores, pool_h1, paper_pos0, m):
    """Draw m fresh sensitive-PC score vectors from g' and their exact IS weights."""
    k, seed = int(row.k), int(row.seed)
    pilot_idx = paper_pos0 if row.label == "paper" else \
        np.random.default_rng(seed).permutation(len(pool_h1))[:k]
    sens = np.array(json.loads(row.sensitive_pcs), int)
    cols = pool_scores[pilot_idx][:, sens]
    h_pilot = pool_h1[pilot_idx]
    mu, sd = cols.mean(0), cols.std(0, ddof=1); sd[sd == 0] = 1
    fz = (cols - mu) / sd; gz = fz[h_pilot == 1]
    bw = SS.normal_ref_bw(fz)
    # KDE smoothing sampler: component center + N(0, bw); mixture picks f or g branch
    branch = RNG.random(m) < ALPHA
    z = np.empty((m, len(sens)))
    z[branch] = fz[RNG.integers(0, len(fz), branch.sum())]
    z[~branch] = gz[RNG.integers(0, len(gz), (~branch).sum())]
    z += RNG.normal(0, 1, z.shape) * bw
    fe = SS.kde_pdf(z, fz, bw); ge = SS.kde_pdf(z, gz, bw)
    w = fe / (ALPHA * fe + (1 - ALPHA) * ge)                       # corrected weights
    return dict(z=z, w=w, sens=sens, mu=mu, sd=sd, pilot_idx=pilot_idx,
                ess=float(w.sum() ** 2 / (w ** 2).sum()),
                sanity_mean_inv_w=float(np.mean(w)))               # E_g'[f/g'] should be ~1

# --------------------------------------------------------------------------- reconstruction
def reconstruct_fields(z, sens, mu, sd, pool_scores, ps, pp, N):
    """New full score vectors: donor pool member's scores with the sensitive PCs replaced."""
    donors = RNG.integers(0, N, len(z))
    full = pool_scores[donors].copy()
    full[:, sens] = z * sd + mu                                    # destandardize
    surf_fields = ps.inverse_transform(full[:, :SS.N_SURF_PC])     # (m, 19136)
    phi_fields = pp.inverse_transform(full[:, SS.N_SURF_PC:])      # (m, 108470)
    return surf_fields, phi_fields, donors

# --------------------------------------------------------------------------- main
def main():
    from scipy.io import savemat
    check_layout()                                                  # fail fast on layout
    assert T_CELL_SRC.exists(), f"t_cell_erase not found at {T_CELL_SRC}"
    pool = RT.load_pool(ROOT); pool_h1 = pool["h1"]; paper_pos0 = pool["paper_pos0"]
    ps, pp, pool_scores, N = fit_pcas()
    OUTDIR.mkdir(exist_ok=True)
    for tag, row in pick_seeds():
        d = OUTDIR / tag; d.mkdir(exist_ok=True)
        s = sample_proposal(row, pool_scores, pool_h1, paper_pos0, M)
        print(f"{tag} ({row.label}): sampled {M} proposal draws | "
              f"ESS(pre) {s['ess']:.0f}/{M} | "
              f"identity mean(w) = {s['sanity_mean_inv_w']:.2f} (want ~1)")
        surf, phi, donors = reconstruct_fields(
            s["z"], s["sens"], s["mu"], s["sd"], pool_scores, ps, pp, N)
        # File/variable names match runC02simcluster_v4_2025.m exactly:
        #   load(porosityUQ.mat).porosity(:, i), load(top_surfacesUQ.mat).top_surfaces(:, i)
        savemat(d / "top_surfacesUQ.mat",
                {"top_surfaces": surf.T.astype(np.float64)})        # (19136, M)
        savemat(d / "porosityUQ.mat",
                {"porosity": phi.T.astype(np.float64)})             # (108470, M)
        shutil.copy(T_CELL_SRC, d / T_CELL_SRC.name)
        np.save(d / "weights.npy", s["w"])
        np.savez(d / "scores.npz", z=s["z"], sens=s["sens"], mu=s["mu"], sd=s["sd"],
                 donors=donors, pilot_idx=s["pilot_idx"])
        json.dump(dict(tag=tag, label=str(row.label), seed=int(row.seed), k=int(row.k),
                       M=M, alpha=ALPHA, case_name=f"is_val_2026_{tag}",
                       csv_speedup=float(row.speedup), csv_p_is=float(row.p_is),
                       ess_pre=s["ess"], mean_w=s["sanity_mean_inv_w"]),
                  open(d / "manifest.json", "w"), indent=2)
    print(f"\nDone -> {OUTDIR}/<tag>/{{top_surfacesUQ,porosityUQ}}.mat"
          f"  (upload to OAK input_data/is_val_2026_<tag>/, sbatch, then "
          f"compare_mrst_validation.py)")

if __name__ == "__main__":
    main()
