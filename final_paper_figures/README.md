# final_paper_figures — assembled 2026-07-28

One file per figure of `Mantilla_Salas_S_et_al_2026_REVISED_tracked_v10.docx`, at the
highest resolution available. "Effective dpi" is computed at the width each figure is
currently placed in v10. Computers & Geosciences asks for ≥300 dpi raster line art.

| file | paper figure | source | pixels | placed width | effective dpi |
|---|---|---|---|---|---|
| Fig1.png | Fig. 1 | figures/Fig_1.png (repo original; v10 embeds a downsampled copy) | 3024×1730 | 6.50 in | 465 |
| Fig2.png | Fig. 2 workflow | Mural v2 export 2026-08-07 (defensive-mixture workflow; also in figures/Fig_2.png) | 2512×1228 | 8.30 in (landscape page) | 303 |
| Fig3.png | Fig. 3 | extracted from v10 (no higher-res source in repo) | 1430×597 | 6.50 in | **220 — below 300** |
| Fig4.png | Fig. 4 | figures/Fig4_synthetic_rerun.png | 1950×945 | 6.50 in | 300 |
| Fig5.png | Fig. 5 (DGSA) | figures/Fig6_dgsa_large_labels.png (v10 embeds a 779×357 compressed copy) | 4050×1860 | 5.00 in | 810 |
| Fig6.png | Fig. 6 A/B/C | figures/Fig6_ABC_panels.png | 3900×1240 | 6.50 in | 600 |
| Fig7.png | Fig. 7 | extracted from v10 (MATLAB figure; no higher-res source in repo) | 1585×906 | 6.12 in | **259 — below 300** |
| Fig8.png | Fig. 8 | figures/Fig5_combined.png | 2040×1839 | 6.50 in | 314 |
| FigB1.png | Fig. B1 | **relabelled 2026-11-23** (R3-8: seed tags s1–s5 → replicate names; bar heights unchanged), `notebooks/make_figB1.py` |
| FigC1.png | Fig. C1 | **regenerated 2026-11-23** (R3-8 relabel: k→L₀, M→L_IS, seeds→replicates, SNIS spelled out, "pool truth"→"pooled reference", x axis now "Cumulative forward simulations"); figures/validation/val_fig4_grid.png | 2972×1603 | 6.50 in | 457 |
| FigC2.png | Fig. C2 | **relabelled 2026-11-23** (R3-8: seed/k tags → replicate names, each panel's PC pair named), `notebooks/make_proposal_space_figures.py` |
| FigE1.png | Fig. E1 | **rebuilt 2026-11-23** (legend said μ_g(weighted) where the text says μ_IS), `notebooks/make_figE1.py`; 3099×1502 px, 6.50 in, 469 dpi |
| FigD1.png | Fig. D1 | **rebuilt 2026-11-23** (title said "the four most sensitive", the phrase the caption dropped), `notebooks/make_figD1.py` |

\* (resolved 2026-08-07: Fig. 2 redrawn with the v2 defensive-mixture workflow and placed at 8.30 in on its landscape page, 303 dpi.)

## Notes

- **Word "compress pictures" is undoing your resolution.** Nine of the twelve images
  embedded in v10 are downsampled copies (typically to 220 dpi) of higher-res repo files.
  When re-inserting, turn off compression: File → Options → Advanced → Image Size and
  Quality → "Do not compress images in file" (or save-as with "preserve fidelity"),
  otherwise Word will squash these again on save.
- **Fig3 and Fig7 have no higher-res source in the repo.** Fig 3 would need re-export from
  the IS notebook (`Final_Script_after_IS_Simulation*.ipynb`); Fig 7 is a MATLAB figure
  (original presumably with the Google Drive / Sherlock material). Fig 7 reaches 300 dpi if
  placed at ≤5.28 in; Fig 3 at ≤4.77 in.
- **FigB1** intentionally keeps the 2.91× anchor bar (labelled "paper" before the 2026-11-23 relabel): the v9/v10 Appendix B text explains
  it is recomputed inside the screening comparison (300 bootstraps, not 3,000) and is not
  the 2.48× anchor, and no body text quotes the bar values.
