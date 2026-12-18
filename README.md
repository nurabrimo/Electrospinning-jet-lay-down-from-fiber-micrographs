# Simulation-based inference of electrospinning lay-down from SEM micrographs

Code and data for the article

> N. Brimo, K. K. Öner, H. Harb and D. Ç. Serdaroğlu, "Simulation-based inference of electrospinning jet lay-down from fiber micrographs", submitted to *Industrial & Engineering Chemistry Research* (2026).

The repository contains everything needed to check the numbers in the article: the 73 micrographs, the simulator, the renderer, the measurement code, the 90,000 simulations used for training and testing, and the scripts that train the estimators, run the inference and produce every figure and table. Trained estimators, posterior samples and figures are not stored; the scripts below write them to `results/` and `figures/`.

Version 1.0.0 is the version used for the article.

## Quick check

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/quick_check.py
```

The script simulates one mat, renders it at the four magnifications and measures it. It should end with `PASSED`; on an Apple M3 laptop it takes a few seconds. Once the estimators have been trained (see below), it also draws the posterior of one real field (control, field 1) and should report a median fiber diameter of about 3.9 µm, the value given in the article.

The estimators are saved as pickled `sbi` objects, so `torch` and `sbi` have to match the versions in `requirements.txt`. No GPU is needed anywhere.

## What is in each folder

| Folder | Content |
|---|---|
| `data/raw/<condition>/` | The micrographs as written by the microscope (FEI TIFF with metadata). Conditions: `control` (no plate drive) and `r1`, `r10`, `r100`, `r1000` (frequency ratio of the two plate pairs). |
| `data/manifest.csv` | One row per file: pixel size, field width, voltage, stage position, time stamp, whether the file is usable (`ok`), whether it is a re-saved duplicate (`dup`), and the field it belongs to. Of 91 files, 73 are unique calibrated micrographs. |
| `simulations/` | `sim_0.npz` to `sim_449.npz`, 200 simulations each. Arrays: `theta` (19 parameters, in the order of `jetsim.NAMES`), `x` (summary vector, 161 numbers), `cond` (index into `control, r1, r10, r100, r1000`), `px` (pixel sizes of the four magnifications). |
| `results/` (created by the scripts) | `models/<condition>_m<0-4>.pt`: the five ensemble members of each condition. `models/<condition>_test.npz`: the 400 held-out simulations. `models/eval_<condition>.npz`: calibration ranks, coverage, and contraction for every subset of magnifications. `real_fields.npz/.csv`: summary vectors of the 12 real fields (23 rows, because some fields have more than one image at a magnification). `real_posterior_v2.npz`: 4,000 posterior samples per row, with and without the 2500× image. `real_ppc_v2.npz`: posterior predictive, withheld-magnification and prior predictive draws. `ppc_summary.csv`, `orientation_mechanism.csv`, `true_diameter_ppc.csv`: the tables behind Fig. 3 and 4 and Tables S7–S9. |
| `figures/` (created by the scripts) | The figures of the article. |
| `src/` | The code (see below). |
| `cluster/` | The two Slurm array scripts used for the simulations and the training. |
| `tests/` | The quick check. |

## Code

| File | Purpose |
|---|---|
| `jetsim.py` | Lay-down simulator (eqn (1)–(6) of the article), parameter names and prior limits. |
| `render.py` | Renders a simulated mat as a secondary-electron image at a given pixel size. |
| `width.py` | Guarded edge-pair measurement of fiber width and orientation. The same function is applied to real and to simulated images. |
| `summary.py` | Reduces one image to 37 numbers and one field to a vector of 156 numbers (plus a 5-number condition code). |
| `simulate.py` | Draws parameters from the prior and runs simulator, renderer, measurement and summary. |
| `augment.py`, `split.py` | Loading of simulation files, tier-masking augmentation, held-out split, parameter set of each condition. |
| `train.py` | Trains one ensemble member (neural spline flow, validation split made by simulation before augmentation). |
| `ensemble.py` | Loads the five members of a condition and samples from their equal-weight mixture. |
| `evaluate.py` | Calibration ranks, coverage, contraction, and contraction for each subset of magnifications. |
| `manifest.py`, `real_summaries.py` | Audit of the image files; summary vectors of the real fields. |
| `infer.py` | Posteriors of the real fields, posterior predictive draws and the withheld-magnification test. |
| `ppc_analysis.py`, `orientation.py`, `true_diam.py` | Predictive p-values and Jensen–Shannon distances; plate axis against fiber axis; diameters before imaging. |
| `fig1.py` … `fig4.py`, `figS1.py`, `toc_graphic.py` | The figures. |
| `make_si.py` | Tables S1–S10, written to `results/supplementary_tables.md`. |

## Reproducing the article

All commands are run from the repository root, in this order.

**Real fields (minutes).**

```bash
python src/manifest.py            # data/manifest.csv
python src/real_summaries.py      # results/real_fields.npz, .csv
```

**Simulations and training (cluster).** See the last part of this section; training writes the 25 estimators to `results/models/`.

**Analysis and figures (minutes, after the inference below).**

```bash
python src/ppc_analysis.py        # results/ppc_summary.csv        (Fig. 4b,c; Tables S8, S9)
python src/orientation.py         # results/orientation_mechanism.csv   (Fig. 3e; Table S7)
python src/make_si.py             # results/supplementary_tables.md     (Tables S1-S10)
python src/fig1.py; python src/fig2.py; python src/fig3.py; python src/fig4.py; python src/figS1.py
```

`manifest.py`, `real_summaries.py`, `ppc_analysis.py` and `orientation.py` are deterministic: given the same posterior draws they give the same tables.

**Inference on the real fields (about 30 min on an Apple M3 laptop, 8 processes).**

```bash
python src/infer.py results/models 40     # posterior samples and predictive draws
python src/true_diam.py
python src/ppc_analysis.py; python src/orientation.py
```

Posterior sampling is not seeded, so medians and intervals change slightly from run to run. In a repeat run the posterior medians of the fiber diameter changed by up to 4%, and no posterior median moved by more than 5% of its prior range. Predictive p-values and Jensen–Shannon distances also change with the 40 predictive draws.

**Calibration and identifiability (several hours on a laptop).**

```bash
python src/evaluate.py results/models 400
```

This rewrites `results/models/eval_<condition>.npz` (Fig. 2, Tables S4 and S5). Pass a smaller number of held-out simulations, for example `20`, and a condition, for example `control`, for a short test: `python src/evaluate.py results/models 20 control`.

**Simulations and training (cluster).** One simulation takes about 5 s on a laptop core, so 90,000 take about 125 core hours. They were run as 450 Slurm array jobs with seeds 5000–5449 (`cluster/simulate_array.sbatch`). The 25 estimators were trained as 25 array jobs on 6 cores each (`cluster/train_array.sbatch`); training stopped after 39–46 epochs.

```bash
python src/simulate.py simulations/sim_0.npz 200 5000       # one of the 450 jobs
python src/train.py simulations control 0 results/models    # one of the 25 members
```

Retrained estimators will not be bit-identical to the ones used for the article, because results depend on the PyTorch version and the hardware, so expect small differences in the posteriors.

## Notes on the data

- There is one mat per condition. Each posterior describes a field of one mat, not the effect of a frequency ratio.
- The `r1` mat was imaged in a different session from the others (15 kV instead of 10 kV, magnifications 14% lower).
- File names repeat between conditions (`1.tif`, `1_001.tif`, …); a micrograph is identified by condition and file name.
- The lower 59 rows of each TIFF hold the microscope's data bar; `common.load` removes them.

## Licence

Code: MIT (`LICENSE`). Data and simulations: CC BY 4.0 (`LICENSE-DATA.md`).

## Use of AI tools

An AI coding assistant was used to write and run this code. The authors checked the analysis and are responsible for it.
