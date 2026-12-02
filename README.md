
[![DOI](https://zenodo.org/badge/1085533276.svg)](https://doi.org/10.5281/zenodo.17480588)
---
# Importance Sampling for Low-Probability Event Estimation under Spatial Uncertainty: Application to Estimating CO₂ Leakage Risk in Carbon Capture and Sequestration


> ## Version 2 (2026)
> Version 2 revises the importance-weight computation (joint densities evaluated at the
> sampled points) and adds a defensive-mixture combined estimator with weights bounded by
> 1/α, a replication study over three pilot sizes, stress tests, and a rare-regime
> re-threshold experiment. The corrected pipeline was validated with six fresh
> out-of-sample MRST batches. The canonical workflow is
> `Final_Script_after_IS_Simulation_CORRECTED.ipynb` together with `revision_tools.py`;
> the v1 notebook is kept for archival completeness and its analysis is superseded.
>
> Headline results: the 95% Chebyshev interval contained the reference in all 67 of the
> 76 initial batches that held enough failures to fit a proposal, and the six fresh MRST
> batches covered it within their bootstrap intervals. The certification cost is
> **1.5 to 2 times** lower than naïve Monte Carlo at the studied risk margin. The number
> of simulations saved grows as the margin tightens, though the ratio itself is largely
> margin independent. The intervals are empirical: no error rate is proved for the
> estimator as implemented.
>
> See `RELEASE_NOTES_v2.md` for the changelog, `HOW_TO_RUN.md` to run it, and
> `REPRODUCIBILITY.md` for what each published number can be checked against.

---

## 🧭 Purpose

Estimating the probability of a rare failure in a subsurface system is expensive, because
each sample is a full forward flow simulation. This repository implements a workflow that
spends those simulations where the failure occurs, and reports how many it saves.

The steps are:

1. **Naïve Monte Carlo baseline** — load reservoir realizations ($m_1$ top-surface geometry,
   $m_2$ porosity) and their leakage outcomes.
2. **Dimensionality reduction and sensitivity screening** — PCA on the fields, then DGSA to
   find the scores that drive leakage.
3. **Proposal construction** — a multivariate kernel density estimate $g(\mathbf{m})$ fitted
   to the sensitive scores of the realizations that leaked.
4. **Reconstruction** — new realizations $m'^{(l)}$ built from proposal draws, for forward
   MRST simulation.
5. **Weighting and analysis** — defensive-mixture weights, effective sample size, and the
   Chebyshev-scaled interval against the risk threshold.

The output is how many fewer simulations the combined naïve+IS estimator needs to cross the
certification criterion, reported as a distribution over replicates rather than one run.

---

## 🧩 Repository Structure

```
GCS_Importance_Sampling_Methodology/
├── notebooks/
│   ├── Final_Script_after_Naive_Simulation.ipynb        (step 1 — naïve batch, PCA, DGSA, MKDE, IS resampling)
│   ├── Final_Script_after_IS_Simulation_CORRECTED.ipynb (step 2, v2 — canonical weighting & certification)
│   ├── Final_Script_after_IS_Simulation.ipynb           (v1 — superseded; see note in its first cell)
│   ├── revision_tools.py            (corrected weights, defensive mixture, variance report, bounds)
│   ├── check_corrected_weights.py   (5-second sanity check of the weight computation)
│   ├── seed_study.py                (25 replicates at each of L₀ ∈ {100, 300, 500})
│   ├── stress_tests.py              (coverage, bounds, the weight-sanity identity, and the rest)
│   ├── task8_rare_regime.py         (re-threshold test at p ≈ 10⁻³)
│   ├── test_dgsa_selection.py       (h₁-only against h₁+h₂ screening)
│   └── synth_rerun_final.py         (synthetic illustrative example, fixed seeds)
│
├── data/                            (Git LFS — see How to Run)
│   ├── Inputs_for_Final_Script_after_Naive_Simulation/
│   └── Inputs_for_Final_Script_after_IS_Simulation/
│
├── figures/                         (figures produced by the analysis scripts)
├── final_paper_figures/             (the figures as the paper prints them)
├── sherlock_scripts/                (HPC launchers for the MRST campaigns)
├── DGSA_Light/                      (distance-based global sensitivity analysis)
├── HOW_TO_RUN.md   REPRODUCIBILITY.md   RELEASE_NOTES_v2.md
├── requirements.txt   setup.py   CITATION.cff   LICENSE.txt
└── README.md
```

---

## ⚙️ How to Run

### 1️⃣ Clone the repository

The `data/` files are stored with **Git LFS**, so install it once before cloning
(`brew install git-lfs` on macOS, `apt install git-lfs` on Linux, then `git lfs install`).
If you cloned without it, run `git lfs pull` inside the repository to fetch the arrays.

```bash
git clone https://github.com/sofia-mantilla/GCS_Importance_Sampling_Methodology.git
cd GCS_Importance_Sampling_Methodology
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Check that the toolbox works

```bash
cd notebooks && python check_corrected_weights.py
```

Five seconds. It reproduces the weight computation and the mixture estimator from the
released batch.

### 4️⃣ Launch the notebooks

```bash
jupyter lab
```

Run them in order: `Final_Script_after_Naive_Simulation.ipynb` first for the pilot, PCA,
DGSA, proposal fit and resampling, then `Final_Script_after_IS_Simulation_CORRECTED.ipynb`
for the weighting, the combined estimator, the effective sample size and the interval.
`HOW_TO_RUN.md` lists the inputs each one expects.

---

## 📊 The workflow

<p align="center">
  <img src="figures/Fig_2.png"
       alt="Workflow for estimating CO₂ leakage probability" width="950"/>
</p>

**Figure 1 (Fig. 2 in the paper). Estimating CO₂ leakage probability with naïve Monte Carlo
and importance sampling.**
An initial batch of realizations **m⁽ˡ⁾** is drawn and forward simulated to give the
prediction variables **h⁽ˡ⁾**. From those come the running estimate **p̂ₙ** and its
Chebyshev-scaled band. If the band has not crossed the risk threshold **p_risk** and more
naïve simulations (**L_add**) are not affordable, the IS branch builds a proposal **g(m)**
on the leakage-prone region (**h₁⁽ˡ⁾ = 1**). Draws from it are reweighted onto the prior.
The weights are then audited with four reference-free diagnostics, and a failed check
returns the workflow to the proposal. The importance weights use the defensive mixture g′
= αf + (1−α)g over the pooled naïve and IS sample, which bounds them above by 1/α (Eq. 12
in the paper); the effective sample size, standard error and combined estimate are
computed over that pooled sample (Eqs. 16, 17 and 27); and the batch-size design rule
gates the IS branch.

---

## 📈 Pipeline overview

| Step | Description | Notebook |
| ---- | ----------- | -------- |
| 1 | Load the naïve Monte Carlo inputs (**m₁** top surfaces, **m₂** porosity) | Naive |
| 2 | Load the leakage outcomes **h₁⁽ˡ⁾** from the forward simulations | Naive |
| 3 | Form the running estimate and its Chebyshev-scaled band | Naive |
| 4 | Evaluate the budget Eq. 8 requires, and whether the band has crossed **p_risk** | Naive |
| 5 | Decide whether importance sampling is needed | Naive |
| 5.1 | PCA on **m₁** and **m₂** | Naive |
| 5.2 | DGSA on the PC scores to find the sensitive ones | Naive |
| 5.3 | Fit the MKDE proposal **g(m)** on the sensitive scores of the failures | Naive |
| 5.4 | Draw new scores from **g(m)** by rejection sampling | Naive |
| 5.5 | Rebuild the realizations (**m₁′**, **m₂′**) from those scores | Naive |
| 6 | Compute the defensive-mixture weights | IS_CORRECTED |
| 7 | Form the pooled estimate and its self-normalized standard error | IS_CORRECTED |
| 8 | Compare the band with **p_risk** and report the crossing index n\* | IS_CORRECTED |

---

## 🗺️ The realizations

<p align="center">
  <img src="figures/Fig_1.png" alt="Example of structural and porosity realizations" width="950"/>
</p>

**Figure 2 (Fig. 1 in the paper). Example reservoir realizations.**
Top-surface structure and porosity vary across naïve Monte Carlo samples. These are the
inputs to the MRST flow simulations. The notebooks analyse the simulation outputs rather
than running the simulations.

---

## 📉 What importance sampling buys

<p align="center">
  <img src="figures/FigZ_enrichment.png" alt="Leakage outcomes for the naive and IS batches" width="760"/>
</p>

**Figure 3 (Fig. 5 in the paper). Leakage outcomes for the two batches of 300 forward
simulations.**
The naïve batch leaks 9 times. The batch drawn from the proposal leaks 95 times. The
weights undo that enrichment, so the estimate stays on the prior while the failures that
carry the information are no longer rare in the sample.

---

## 📊 Results

Across 67 replicate batches at three pilot sizes, the combined naïve+IS estimator reaches
the certification criterion at a median cost **1.61×** lower than naïve Monte Carlo at
L₀ = 300 and **1.72×** lower at L₀ = 500, taken over the replicates that certify. In round
numbers that is a median 2,690 simulations against the 4,336 the naïve rule requires at the
same rate. The 95% Chebyshev interval contained the reference in all 67 replicates.

<p align="center">
  <img src="figures/Fig5_replication_rebuilt.png" alt="Replication distributions across pilot sizes" width="860"/>
</p>

**Figure 4 (Fig. 8 in the paper). Replication over independent initial batches.**
The data-analytic half of the workflow is repeated on 25 independent initial batches at
each of L₀ ∈ {100, 300, 500}, plus the case-study batch as the anchor. The figure shows the
distributions those replicates produce, which is why the cost advantage is quoted as a band
rather than as a single number. At L₀ = 100 fewer than half the batches hold enough
failures to start, which is what the batch-size rule predicts.

---

## 📦 Data

The released inputs are in `data/Inputs_for_Final_Script_after_Naive_Simulation/` and
`data/Inputs_for_Final_Script_after_IS_Simulation/`. They are the 300-realization initial
batch and the quantities derived from it, released with the operator's permission.

They are tracked with Git LFS. A plain `git clone` without LFS, or a source zip downloaded
from GitHub, gives pointer files of about 130 bytes instead of arrays. Install Git LFS and
run `git lfs pull`, or take the data archive attached to the Zenodo record.

The full 9,993-member reference ensemble behind the replication study is operator data and
is not released. `REPRODUCIBILITY.md` states, for every published table and figure, whether
it is recomputable from this repository, auditable from deposited results, or dependent on
data that is not released.

---

## 📚 Citation

If you use this repository or reproduce any part of the workflow, please cite:

> **Mantilla Salas, S., Kloeckner, J., Yin, D. Z., Zechner, M., & Caers, J. (2026), version 2.**
> *Importance Sampling for Low-Probability Event Estimation under Spatial Uncertainty: Application to Estimating CO₂ Leakage Risk in Carbon Capture and Sequestration.*
> **Zenodo.** [![DOI](https://zenodo.org/badge/1085533276.svg)](https://doi.org/10.5281/zenodo.17480588)

---

## 👩‍🔬 Author and License

**Author:** Sofia Mantilla Salas
**Affiliation:** Stanford University — Doerr School of Sustainability, Mineral X

📧 **Email:** [sofiams@stanford.edu](mailto:sofiams@stanford.edu)
🔗 **GitHub:** [sofia-mantilla](https://github.com/sofia-mantilla)

Released under the MIT License. See `LICENSE.txt`.
