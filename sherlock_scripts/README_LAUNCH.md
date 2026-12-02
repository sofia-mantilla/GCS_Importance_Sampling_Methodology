# Launch checklist — fresh MRST validation (6 seeds × 50 runs)

Seed set (stress-test-driven, see TESTS_LOG §J): `paper`, `worst`, `p25`, `median`, `p75`,
`nocert` (= `k300_s4`, p̂=0.052 ≥ p_risk — the false-alarm seed). Case names on Sherlock:
`is_val_2026_<tag>`.

## 1. Mac — generate inputs (~30–60 min, mostly PCA)
```bash
cd ~/Documents/GitHub_Sofia/GCS_IS_Folder && source .venv/bin/activate
cd notebooks && python mrst_validation_prep.py
```
Prereq: `POOL_SURF`/`POOL_PHI` paths set in `seed_study.py` (GDrive `Inputs_jupyter/empirical_10000_cluster_2025/`).
Watch for: `layout check ... OK`, `PCA refit check < 1e-3`, and per-seed `mean(w) ≈ 1`.
Output: `notebooks/mrst_validation/<tag>/` with `top_surfacesUQ.mat`, `porosityUQ.mat`,
`t_cell_erase_...mat`, `weights.npy`, `scores.npz`, `manifest.json`.

## 2. Mac — upload inputs + these scripts
```bash
OAK=/oak/stanford/groups/jcaers/sofiams/mrst_ccs/struct_phi_case_1
cd ~/Documents/GitHub_Sofia/GCS_IS_Folder
for tag in paper worst p25 median p75 nocert; do
  rsync -av notebooks/mrst_validation/$tag/*.mat \
    sofiams@dtn.sherlock.stanford.edu:$OAK/input_data/is_val_2026_$tag/
done
rsync -av sherlock_scripts/runMRST_is_val_2026_*.sh \
  sofiams@login.sherlock.stanford.edu:/home/users/sofiams/code-dev/CCS_structure/Functions/
```
(~90 MB per seed; rsync creates the destination folders.)

## 3. Sherlock — prepare
```bash
ssh sofiams@login.sherlock.stanford.edu
OAK=/oak/stanford/groups/jcaers/sofiams/mrst_ccs/struct_phi_case_1
ls $OAK/input_data/is_val_2026_*            # confirm 3 .mat files per case
for tag in paper worst p25 median p75 nocert; do
  mkdir -p $OAK/output_cluster/is_val_2026_$tag   # sbatch -o/-e dirs MUST pre-exist
done
cd ~/code-dev/CCS_structure && git pull      # runC02simcluster_v4_2025.m current
```

## 4. Sherlock — QC first (one interactive run, ~10 min)
```bash
sh_dev -t 30 -m 8GB          # or: srun -p serc -t 0:30:00 --mem 8GB --pty bash
module load matlab
cd ~/code-dev/CCS_structure/Functions
matlab -nodisplay -r "runC02simcluster_v4_2025('is_val_2026_paper','1'); exit"
ls -la $OAK/simulations/is_val_2026_paper/   # expect CO2_flow_vols_sat_1is_val_2026_paper.mat
```
Only proceed if the file appears and the run printed the years loop without errors.

## 5. Sherlock — submit all six arrays (300 tasks, ~15–30 min wall)
```bash
cd ~/code-dev/CCS_structure/Functions
for tag in paper worst p25 median p75 nocert; do sbatch runMRST_is_val_2026_$tag.sh; done
squeue -u sofiams                            # watch; empty = done
grep -il "error" $OAK/output_cluster/is_val_2026_*/*.out | head   # post-mortem
for tag in paper worst p25 median p75 nocert; do
  echo "$tag: $(ls $OAK/simulations/is_val_2026_$tag | wc -l)/50"
done
```
Missing indices (rare node failures): resubmit with `--array=<missing,indices>` on the same script.

## 6. Mac — bring outputs back + close the loop
```bash
for tag in paper worst p25 median p75 nocert; do
  rsync -av sofiams@dtn.sherlock.stanford.edu:$OAK/simulations/is_val_2026_$tag/ \
    "~/Library/CloudStorage/OneDrive-Stanford/Research_Stanford/Research_files/Sherlock/transmit_sync/mrst_ccs/struct_phi_case_1/simulations/is_val_2026_$tag/"
done
```
Consolidate per-run .mat → `vol.npy` (50,5) + `totVol.npy` (50,) into each
`notebooks/mrst_validation/<tag>/` (scipy.io.loadmat loop; index i = run i), then:
```bash
cd notebooks && python compare_mrst_validation.py
```
Pass criteria: every seed's fresh SNIS CI covers pool p = 0.0287; `nocert`'s fresh
estimate should pull back toward truth (the false alarm self-corrects); mean(w) ≈ 1.
Log the outcome in TESTS_LOG.md §J as T9-run.

## Notes
- `--time=00:20:00` is the per-task kill limit (actual ≈ 4 min) — keep the margin.
- No `%` throttle on `--array=1-50`: 6×50 = 300 short tasks backfill fast on serc.
- SGeMS is NOT involved; MRST-2021b + MATLAB R2022b module already on Sherlock.
- If `/oak/stanford/groups/jcaers/...` doesn't resolve, try the old
  `/oak/stanford/schools/ees/jcaers/...` and update the scripts' OAK paths.
