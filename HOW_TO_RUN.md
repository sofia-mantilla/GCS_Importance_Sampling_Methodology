# How to run the revision code (VS Code)

Everything below uses your existing `.venv` (Python 3.13 + numpy, pandas, scipy,
scikit-learn, statsmodels, DGSA_Light). Nothing to install.

---

## STEP 0 — open the project
1. VS Code → **File → Open Folder…** → select
   `/Users/sofiamantillasalas/Documents/GitHub_Sofia/GCS_IS_Folder`
2. You should see `notebooks/`, `data/`, `DGSA_Light/` in the sidebar.

## STEP 1 — pick the right Python
1. **⇧⌘P** → type **Python: Select Interpreter** → Enter.
2. Choose the one labelled **`.venv`** (`./.venv/bin/python`, Python 3.13.1).
   - If missing: "Enter interpreter path" → Find → `GCS_IS_Folder/.venv/bin/python`.

## STEP 2 — open a terminal
1. **Terminal → New Terminal** (or **⌃`**).
2. The prompt should start with `(.venv)`. If not, type:
   ```
   source .venv/bin/activate
   ```

---

## RUN #1 — the quick check (do this first; ~5 seconds, no big files)
```
cd notebooks
python check_corrected_weights.py
```
Expect to see:
- buggy ESS ≈ 297  vs  corrected ESS ≈ 4.5   (the bug)
- mixture fix raising ESS back to ≈ 75 at alpha 0.2   (the fix)
- the variance numbers in Reviewer-2's form
- Chebyshev vs Wilson sample sizes (~5x)
- final line: "Done. If you see this, the toolbox works on your machine."

If you see that last line, everything is wired correctly.

---

## RUN #2 — the seed study (the bigger one; needs the pool input files)
This one builds the multi-seed replication + batch-size results for the appendix.

1. Open `notebooks/seed_study.py`. Near the top, set these two paths to your local
   copies of the pool input fields (in your Google Drive folder
   `Inputs_jupyter/empirical_10000_cluster_2025/`):
   ```python
   POOL_SURF = Path(".../empirical_10000_cluster_2025/surfaces.npy")
   POOL_PHI  = Path(".../empirical_10000_cluster_2025/porosity.npy")
   ```
2. (Optional first time) set `N_SEEDS = 3` and `BATCH_SIZES = [300]` for a fast trial.
3. Run:
   ```
   python seed_study.py
   ```
4. Output: a table in the terminal + a file `seed_study_results.csv` in `notebooks/`.

NOTE — memory: `porosity.npy` is ~8 GB. Loading it + PCA is heavy on a laptop.
If it is slow or crashes:
- start with surfaces only (comment out the porosity PCA) to confirm it runs, or
- tell Claude and we'll switch to a lighter PCA (randomized/incremental) or a subset.

---

## Common hiccups
- `No module named 'revision_tools'` → you're not in `notebooks/`. Run `cd notebooks`.
- `No module named 'statsmodels'` (or numpy…) → wrong interpreter; redo STEP 1, make
  sure the prompt shows `(.venv)`.
- `FileNotFoundError` for a .pkl/.npy → you opened the wrong top folder in STEP 0
  (must be the one containing `data` and `notebooks`).

## What each file is
- `notebooks/check_corrected_weights.py` — the quick proof of the bug + the fix (RUN #1).
- `notebooks/seed_study.py` — multi-seed + batch-size study for the appendix (RUN #2).
- `notebooks/revision_tools.py` — shared math both scripts use (reuses DGSA_Light,
  sklearn PCA, statsmodels MKDE). You don't run this directly.
