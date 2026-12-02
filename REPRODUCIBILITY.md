# Reproducibility

What in this archive reproduces what, and what it cannot reproduce.

The case study uses an operator's reservoir ensemble that cannot be released. This file
states plainly which published objects can be recomputed from the archive, which can be
audited from shipped intermediate results, and which can be neither.

**Environment.** Python 3.13.1 with the exact versions pinned in `requirements.txt`. The
kernel density estimates and the DGSA bootstrap are sensitive to library versions, so a
`>=` range does not reproduce the reported numbers.

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

`DGSA_Light` is vendored in this repository (MIT, © 2019 David Zhen Yin). Earlier releases
recorded it as a git submodule with no `.gitmodules` entry, so a clean clone could not
import it. That is fixed; no separate checkout step is needed.

---

## Three tiers

| tier | meaning |
|---|---|
| **Recomputable** | runs end to end from files in this archive |
| **Auditable** | the generating inputs are not public, but the per-replicate results are shipped, so every published number can be checked |
| **Not reproducible** | depends on the operator ensemble; stated as such in the paper |

---

## Recomputable from this archive

| what | how | inputs |
|---|---|---|
| Corrected-weight verification: buggy ESS 297.4/300 vs corrected 4.5/300, CV 8.1, max weight share 46%, mixture ESS at α = 0.1/0.2/0.3, Var[h] = 0.0291 vs Var[p̂] = 9.7e-5, Chebyshev-vs-Wilson ≈ 5× | `python notebooks/check_corrected_weights.py` | `data/Inputs_for_Final_Script_after_IS_Simulation/` |
| Single-batch weighting and certification (the pooled estimate, ESS, Chebyshev band) | `notebooks/Final_Script_after_IS_Simulation_CORRECTED.ipynb` | same |
| PCA, DGSA screening, proposal construction, resampling | `notebooks/Final_Script_after_Naive_Simulation.ipynb` | `data/Inputs_for_Final_Script_after_Naive_Simulation/` |
| Pilot-dependence diagnostic (leave-one-out pooled estimate) | `python notebooks/loo_dependence.py` | `data/Inputs_for_Final_Script_after_IS_Simulation/` |
| The 300 proposal model realizations, rebuilt from the published scores and PCA basis | `python notebooks/reconstruct_is_realizations.py` | both `data/Inputs_for_*` folders |
| The two-dimensional illustrative example | `python notebooks/synth_rerun_final.py` | self-contained, seeds `np.random.seed(0)` and `default_rng(1)` |

The `data/Inputs_for_*` arrays are tracked with Git LFS. Clone with `git lfs install`
first, or download the archive from the Zenodo record, which contains the files directly.

## Auditable but not recomputable

These depend on `data/real_paper_data/pool_empirical/`, the 9,993-member operator ensemble,
and on the derived PCA score caches. None of those can be released. The per-replicate
results are shipped instead, so the published summaries can be checked arithmetically.

| published object | shipped evidence | check |
|---|---|---|
| Table 2, combined cost 2,690 | `notebooks/stress_test_results/t9_certification.csv` | median of `n_cert_incl_pilot` over the rows with a finite value at `k = 300` |
| Table 2, naïve 4,336 and Wilson 833 | — | closed form: `κ²p(1−p)/(p_risk−p)²` and the `z²` equivalent, at the evaluation-sample rate p = 0.028667 |
| Table 3 | — | arithmetic on Table 2 |
| Replication distributions (Fig. 8a) | `t9_certification.csv`, `t1_coverage.csv`, `t2_bound_comparison.csv` | speed-up = 4,336 / `n_cert_incl_pilot` |
| Self-normalised vs unnormalised bias | `t5_snis_bias.csv` | `rel_bias_snis`, `rel_bias_unnorm` |
| Reference-free weight identity | `t3_weight_identity.csv` | `abs_dev` is \|E_f[g′/f] − 1\| |
| Disjoint-evaluation check | `t4_split_pool.csv` | `speedup_orig` vs `speedup_disjoint` |
| Sensitive-PC selection stability | `t8_pc_selection.csv` | |
| Pilot feasibility design rule | `t6_pilot_feasibility.csv` | binomial P(≥2 failures) |
| Per-replicate weights | `replicates_cache.npz` | |

**Important caveat on the anchor configuration.** The published case-study batch is defined
by stored indices in `data/real_paper_data/pool_empirical/paper_batch_pool_pos0.npy`, not by
a seed. No random seed reproduces it; this was tested against `{0, 1, 2, …, 54321}` across
three selection methods and none matched (`TESTS_LOG.md`, entry C7). The `seed` column for
the `paper` row in `seed_study_results.csv` reads `0`, which is a placeholder and not the
generating seed. Replicates other than the anchor **are** seed-defined, as recorded below.

## Not reproducible from any public artifact

| object | why |
|---|---|
| Fig. 5 (DGSA screening) | drawn from the operator ensemble; no generating script was retained |
| Fig. 6 panels A–C | assembled interactively; no script retained |
| Fig. 7 (reconstructions and saturation) | produced in MATLAB; the source was not retained |
| Fig. 8 panel b | depends on the anchor batch above |
| Appendix C validation figures | `notebooks/make_validation_*.py` are included, but they read the 299 fresh MRST outputs (~260 MB) and the operator pool |

## Seeds

| where | seed |
|---|---|
| `stress_tests.py` evaluation sample | `default_rng(0)`, 3,000 draws from the pool |
| `stress_tests.py` t2 / t3 / t5 / t7 / t9 | `123`, `7`, `42`, `11`, `99` respectively |
| `seed_study.py` per-replicate | the `seed` column of `seed_study_results.csv`; pilot indices are `default_rng(seed).permutation(N)[:k]` |
| `seed_study.py` PCA | `random_state=0` |
| `task8_rare_regime.py` | `default_rng(2026)` for feasibility, `10_000 + seed` per replicate |
| `synth_rerun_final.py` | `np.random.seed(0)` and `default_rng(1)` |
| `loo_dependence.py` | none; the computation is deterministic |
| `Final_Script_after_Naive_Simulation.ipynb` | **unseeded.** The DGSA bootstrap and the KDE resampling draw without a fixed seed, so re-running gives a different proposal batch. This is a known limitation of the shipped notebook. |

## Version

This archive is version 2.1. Version 2.0 (Zenodo, 7 August 2026) corrected the importance
weights of version 1 but shipped a Data Availability statement that overstated what the
archive contains, and its Git LFS payload did not transfer into the Zenodo record. Both are
fixed here. See `RELEASE_NOTES_v2.md` for the v2 changelog.
