"""Rebuild the importance-sampling model realizations from the published archive.

The archive stores the proposal batch as seven principal-component scores per
realization rather than as reservoir models, because the models are recoverable from
what is already published. This script does that recovery, so a reader can obtain the
300 proposal realizations and, with MRST, re-simulate them.

Everything used here is in the public archive. No access to the 9,993-member
reference ensemble is required.

Run:  .venv/bin/python notebooks/reconstruct_is_realizations.py
Out:  data/reconstructed_IS/surfaces_IS.npy, porosity_IS.npy
"""

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
NAIVE = HERE.parent / "data" / "Inputs_for_Final_Script_after_Naive_Simulation"
IS = HERE.parent / "data" / "Inputs_for_Final_Script_after_IS_Simulation"
OUT = HERE.parent / "data" / "reconstructed_IS"

# The seven sensitivity-selected components, in the order they appear in
# RS_failure_sensitive_scores.npy. Recovered by matching that file against a PCA of the
# published fields; every column matches to within the standardisation convention.
#   ('s', i) is the i-th principal component of the surfaces, zero-based.
SENSITIVE = [("s", 0), ("s", 5), ("s", 2), ("s", 6), ("p", 234), ("s", 4), ("p", 169)]
#              PC1-surf  PC6-surf PC3-surf PC7-surf  PC235-phi  PC5-surf  PC170-phi

POROSITY_FLOOR = 0.001          # as applied in the original workflow


def main():
    # 1. the published prior batch, one realization per column
    m1 = np.load(NAIVE / "surfaces.npy").T          # 300 x 19,136
    m2 = np.load(NAIVE / "porosity.npy").T          # 300 x 108,470

    # 2. the principal-component basis, fitted on that batch
    p1 = PCA(n_components=m1.shape[0] - 1, random_state=0).fit(m1)
    p2 = PCA(n_components=m2.shape[0] - 1, random_state=0).fit(m2)
    s1, s2 = p1.transform(m1), p2.transform(m2)

    # 3. the standardisation the proposal was fitted in
    raw = np.column_stack([(s1 if k == "s" else s2)[:, i] for k, i in SENSITIVE])
    mu, sd = raw.mean(0), raw.std(0)

    # 4. the published proposal draws, returned to score units
    scores = np.load(IS / "RS_failure_sensitive_scores.npy") * sd + mu

    # 5. substitute only the sensitive components, leaving the rest at their prior values
    S1, S2 = s1.copy(), s2.copy()
    for j, (k, i) in enumerate(SENSITIVE):
        (S1 if k == "s" else S2)[:, i] = scores[:, j]

    # 6. back to field space
    surfaces = p1.mean_ + S1 @ p1.components_
    porosity = np.clip(p2.mean_ + S2 @ p2.components_, POROSITY_FLOOR, None)

    OUT.mkdir(exist_ok=True)
    np.save(OUT / "surfaces_IS.npy", surfaces.T)
    np.save(OUT / "porosity_IS.npy", porosity.T)

    print(f"  surfaces {surfaces.shape}  depth {surfaces.min():.0f} to {surfaces.max():.0f} m")
    print(f"  porosity {porosity.shape}  {porosity.min():.3f} to {porosity.max():.3f}")
    print(f"  mean change from the prior realization each was built on: "
          f"{np.abs(surfaces - m1).mean():.1f} m in depth, "
          f"{np.abs(porosity - m2).mean():.4f} in porosity")
    print(f"  written to {OUT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
