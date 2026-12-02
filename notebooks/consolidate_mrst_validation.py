"""
consolidate_mrst_validation.py — per-run Sherlock .mat -> vol.npy / totVol.npy per seed.

Reads mrst_validation/<tag>/raw/CO2_flow_vols_sat_<i><case>.mat (i = 1..M, MATLAB
1-based) and writes into mrst_validation/<tag>/:
  vol.npy         (M, 5)  — NaN rows for missing runs
  totVol.npy      (M,)    — NaN for missing runs
  present_idx.npy (n,)    — 0-based indices of runs actually present
compare_mrst_validation.py subsets weights by present_idx, so a missing run is
dropped from the estimate (and reported) rather than silently treated as non-leaking.

Run on the Mac .venv (scipy).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
VDIR = HERE / "mrst_validation"
M = 50

def main():
    for d in sorted(VDIR.iterdir()):
        raw = d / "raw"
        if not raw.is_dir():
            continue
        case = json.load(open(d / "manifest.json"))["case_name"]
        vol = np.full((M, 5), np.nan)
        tot = np.full(M, np.nan)
        present = []
        for i in range(1, M + 1):
            f = raw / f"CO2_flow_vols_sat_{i}{case}.mat"
            if not f.exists():
                continue
            m = loadmat(f)
            vol[i - 1] = np.ravel(m["vol"])[:5]
            tot[i - 1] = float(np.ravel(m["totVol"])[0])
            present.append(i - 1)
        present = np.asarray(present, int)
        np.save(d / "vol.npy", vol)
        np.save(d / "totVol.npy", tot)
        np.save(d / "present_idx.npy", present)
        missing = sorted(set(range(M)) - set(present.tolist()))
        msg = "" if not missing else f"  MISSING runs (1-based): {[i+1 for i in missing]}"
        print(f"{d.name}: {len(present)}/{M} consolidated{msg}")

if __name__ == "__main__":
    main()
