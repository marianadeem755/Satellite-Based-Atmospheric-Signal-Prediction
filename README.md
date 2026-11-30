# OBSCURA: Satellite AI Research Challenge

**Learning Events, Not Places: Predicting Five Atmospheric Targets at Unseen Industrial Sites**

**Kaggle team: Obscura Nexus Quartet**

This repository contains multiple versions of our team's OBSCURA competition solutions. Each notebook presents its own approach to satellite image feature extraction, target-specific model development, site-based validation, and prediction generation. The notebooks document our progress and experiments across different versions.

| | |
|---|---|
| Team | Obscura Nexus Quartet |
| Targets | 5 (`t_ch4`, `t_no2`, `t_co`, `t_aai`, `t_firms`) |
| Training data | 3,218 rows from 81 sites |
| Test data | 1,221 rows from **new sites**, later in time |
| Inputs | 29 tabular columns + one 14-layer image chip per row |
| Metric | MCRMSE (mean of the 5 per-target RMSEs, lower is better) |
| Libraries | Python, NumPy, pandas, SciPy, scikit-learn, CatBoost, and other libraries used across the notebook versions |

## Contents

1. [Problem](#1-problem)
2. [Data](#2-data)
3. [Notebook Versions](#3-notebook-versions)
   - [Version 1 (V1)](#version-1-v1)
      - [Data handling details](#data-handling-details)
      - [Approach in one picture](#approach-in-one-picture)
      - [Features](#features)
      - [Models](#models)
      - [Validation protocol](#validation-protocol)
      - [Results](#results)
      - [What worked and what did not](#what-worked-and-what-did-not)
      - [Limitations](#limitations)
      - [How to run](#how-to-run)
   - [Version 2 (V2)](#version-2-v2)
      - [V2 Approach](#v2-approach)
      - [V2 Model of Each Target](#v2-model-of-each-target)
      - [V2 Validation Protocol](#v2-validation-protocol)
      - [V2 Results](#v2-results)
      - [V2 Notes and Limitations](#v2-notes-and-limitations)
      - [V2 Integrity](#v2-integrity)
      - [V2 How to Run](#v2-how-to-run)
   - [Version 3 (V3)](#version-3-v3)
      - [V3 Overview](#v3-overview)
      - [V3 Part 1: v14 Prediction Pipeline](#v3-part-1-v14-prediction-pipeline)
      - [V3 Part 2: Updated v102 Pipeline](#v3-part-2-updated-v102-pipeline)
      - [V3 Final Blending](#v3-final-blending)
      - [V3 Results](#v3-results)
      - [V3 How to Run](#v3-how-to-run)
   - [Version 4 (V4)](#version-4-v4)
      - [V4 Overview](#v4-overview)
      - [V4 Feature Engineering](#v4-feature-engineering)
      - [V4 Target-Specific Models](#v4-target-specific-models)
      - [V4 Validation and Calibration](#v4-validation-and-calibration)
      - [V4 Results](#v4-results)
      - [V4 How to Run](#v4-how-to-run)
4. [Team and rules](#4-team-and-rules)
---

## 1. Problem

**Motivation.** Methane is one of the fastest ways to slow near-term warming, and many methane leaks come from oil, gas and coal sites. Those same sites burn and vent other things as well, so nitrogen dioxide, carbon monoxide, smoke and heat appear in the same places, and the same winds carry all of them. Satellites are the only tool that covers every site on a regular basis, but a satellite measurement is only useful on days when it works: clouds block the view, quality filters throw away unreliable pixels, and the signal from one facility is small next to the measurement noise.

**Sentinel-2** takes sharp pictures of the ground at 10 to 60 m, showing bright flares, bare ground and built-up areas. The gas instrument that provides the targets, **TROPOMI on Sentinel-5P**, sees pixels several kilometres wide (about 7 by 7 km for methane and CO). OBSCURA puts the two kinds of data in one task and asks how much a **Sentinel-2 image of the site and the weather and terrain around it** can say about the gases, for sites the model has never seen and in a later period.

**The task.** Each row is one **sample**: a site at a point in time. From weather, terrain, calendar columns and one 14-layer satellite chip, we predict five standardized quantities that other satellites measured over the same place and days:

| Target | Signal |
|---|---|
| `t_ch4` | Methane |
| `t_no2` | Nitrogen dioxide |
| `t_co` | Carbon monoxide |
| `t_aai` | Aerosol index |
| `t_firms` | Fire score |

Targets are scaled so that **predicting 0 gives an RMSE of about 1.0** on every target. Zero is therefore the safe baseline, and a prediction is only useful where it beats zero on unseen sites.

**What makes it hard**

- **New places, later period.** Test sites never appear in training. A model that memorizes sites looks excellent on a random split and fails on the test set.
- **Very few sites.** With about 40 rows per site, flexible models fit site-specific noise instead of real physics.
- **Weak signal for methane and CO.** These two make up 40% of the score and carry almost no learnable signal.
- **Missing labels.** A blank target means "not measured" (for example, cloud filtered). Blanks are skipped in training, evaluation and scoring, but all five columns are still predicted for every row.

## 2. Data

| File | Shape | Holds |
|---|---|---|
| `train.csv` | 3218 x 36 | `sample_id`, `site_key` (train only), 29 features, 5 targets |
| `test.csv` | 1221 x 30 | `sample_id` and the same 29 features |
| `sample_submission.csv` | 1221 x 6 | Required output format |
| `images/<sample_id>.tif` | one per row | 14-layer chip |

**Chip layers:** 12 spectral bands (B1 to B12; B11 and B12 are the key shortwave-infrared bands for heat and fire), a scene classification layer (SCL) and a cloud probability layer (CLDPRB).

**The 29 tabular columns** fall into four groups: weather (temperature, humidity, wind speed, precipitation, solar radiation), terrain (elevation, slope), calendar (cyclic month encoding) and supplied image summaries (cloud fraction and 18 image indices).

## 3. Notebook Versions

### Version 1 (V1)
**Notebook Link:** `[satellite-based-atmospheric-prediction-v3(1).ipynb](https://www.kaggle.com/code/mnkaggler/satellite-based-atmospheric-signal-prediction-v1)`

**Note:** Version labels such as v102, v103, v138, and v14 refer to individual model experiments and pipeline variants, not the repository's notebook version numbers.

#### Data handling details

**Rules the code follows**

- `site_key` exists only in train. It is **never a feature**. It is used only to build site-grouped folds.
- Only **clear pixels** are used: cloud probability below 40 and no zero in B1 to B12, with a safe fallback when fewer than 500 pixels qualify.
- Elevation and slope are kept out of the tree models, because terrain values would help a tree identify a site. Ridge keeps them.
- Assertions stop the run early if anything is off: 29 tabular columns, unique ids, the same id order in test and sample submission, no infinite feature values.

#### Approach in one picture

```
 chips (14 layers) ─► clear-pixel mask ─► feature families ─┐
                                                            ├─► per-target matrices ─► model teams
 29 tabular columns ─► weather / season features ───────────┘            │
                                                                         ▼
 site-grouped out-of-fold predictions ─► shrinkage per target ─► candidate selection (adoption rule)
                                                                         │
                                          final fit on all rows ◄────────┘
                                                  │
                                                  ▼
                                   fire floor ─► submission.csv
```

Core idea: **features that describe a place** let a flexible model memorize a site, while **features that describe an event** (a hot pixel, a texture contrast, calm air) can carry over to new sites. Each target gets only the features and models that help on unseen sites.

#### Features

All chip statistics are computed from clear pixels and cached to disk, so each chip is processed once.

| Group | Size | What it describes |
|---|---|---|
| Weather and season | 8 | Supplied weather and cyclic month columns |
| Supplied cloud + image indices | 19 | Cloud fraction and 18 supplied indices |
| `img_` chip statistics | 83 | Per-band mean, spread, 10th and 90th percentile; NDVI, NDWI, NBR, SWIR ratio; scene-class and cloud shares |
| `x_` / `a_` ratios | 21 / 7 | Cross-band ratios and variation; ratios of neighboring bands |
| `v2_` haze and texture | 20 | Haze-style ratios and texture measures |
| `v3` hot-pixel base | 16 | Top-1, top-10 and top-100 brightness of B11 and B12, z-score pixel counts |
| `v4` / `v7` | 19 / 15 | Connected hot areas, hot-pixel band ratios and position; B12 thresholds and hot-area share |
| `v16` brightness | 36 | Brightness percentiles and bare-surface measures (hot part: 17 columns) |
| `v17` / `v23` | 10 / 13 | Smoothed hot-pixel ranks and local top values; finer B12 minus B8A rank features |
| `v19` urban texture | 18 | Local contrast of B8, B4 and B11 at three scales, edge density, local std, NDBI |

**Targeted interactions (chosen from physical reasoning, not tested as mechanisms)**

- **P1 (NO2, 5 columns):** 1/wind speed and its product with four urban-texture columns. Calm air keeps NO2 near where it is made.
- **A2 (aerosol, 5 columns):** solar radiation times four surface columns (bare-surface share, share of B12 above 0.30, share of B2 above 0.15, 90th percentile of B1/B2), plus temperature times bare-surface share. Heat over dry ground lifts dust.
- **F1 (fire):** finer rank features (1st, 5th, 25th hottest pixel, and so on).

#### Models

Models are small on purpose. With 81 sites a deep model learns each site's average.

| Model | Settings | Role |
|---|---|---|
| Histogram gradient boosting (HGB) | depth 3, 200 iterations, learning rate 0.05, min leaf 40, L2 = 1 | All targets; also random-subspace copies |
| Ridge | alpha 100, median imputation, quantile transform to normal | All targets |
| CatBoost | depth 4, 250 iterations, learning rate 0.06, L2 leaf 5 | Fire |
| SVR | C = 1, epsilon 0.1 | Fire, second member |
| Two-stage fire model | A classifier estimates the chance *p* that a row is in the hot group; prediction = *p* x high-fire HGB + (1 - *p*) x low-fire HGB | Fire |

**Per-target setup**

| Target | Columns | Team | Shrink |
|---|---|---|---|
| `t_ch4` | base set (174) | HGB + Ridge | 0.40 |
| `t_no2` | base + urban texture + P1 (197 full / 67 lean) | HGB + Ridge, full and lean averaged 50/50 | 0.938 |
| `t_co` | base set (174) | HGB + Ridge | 0.488 |
| `t_aai` | base + brightness + A2 (215 full / 85 lean) | HGB + Ridge, full and lean averaged 50/50 | 1.00 |
| `t_firms` | hot-pixel families, D1 pruning (118) | Two-stage + Ridge + CatBoost, averaged with an SVR version | 1.00 |

**D1 pruning for fire.** The fire model drops 130 whole-image columns (83 `img_`, 21 `x_`, and 26 "other" columns holding the 7 `a_` ratios, the cloud fraction and the 18 image indices; 132 for Ridge, which also drops elevation and slope). What stays: weather and season, haze and texture, and the hot-pixel families.

**Lean copies (v102).** For `t_no2` and `t_aai`, dropping the same columns outright hurt, so the final model averages a full and a lean copy.

**Training safeguards**

- Targets are clipped at the 1st and 99th percentile *inside each training fold only*.
- Imputation and transforms are fitted on the training part of each fold only.
- **Shrinkage:** one multiplier per target, picked from 21 values between 0 and 1 on out-of-fold predictions, blends the prediction with 0.
- **Fire floor:** `t_firms` cannot go below the no-detection level (the training minimum, -0.439). A value below it is farther from every possible truth than the floor itself, so clipping can only reduce error.

#### Validation protocol

Rows from one site share weather, terrain and surface, so ordinary cross-validation leaks site identity. **Every number that guides a decision here comes from splits that hold out whole sites.**

- **Out-of-fold predictions** for shrinkage come from site-grouped 5-fold splits, with a check that no site is in both train and validation. Sites are weighted by 1/sqrt(rows) so large sites do not dominate.
- **Half-site comparisons:** split the 81 sites into two random halves, choose settings on one half and score on the other. 4 partitions x 20 splits x 2 directions = **160 runs**. Every candidate sees identical splits.
- **Adoption rule, fixed before looking at results.** An idea is kept only if overall MCRMSE improves by at least **0.001**, in at least **75%** of runs, and by at least 0.001 in **each of two partition groups**. A pass is only a candidate and must repeat on fresh partitions.
- **Wider ensembles (v103).** Four candidates (W103a to W103d) with more members per target replace the v102 model only if they beat it by at least 0.0005.

#### Results

**Local, on held-out sites** (from the project write-up)

| Run | What it is | MCRMSE |
|---|---|---|
| Predict 0 | Baseline | 0.9967 |
| E1 | HGB + Ridge + two-stage fire + hot-pixel features + A2 | 0.8602 |
| E2 | E1 + D1 pruning for fire | 0.8549 |
| E3 | E2 + 50/50 lean average for `t_aai`, `t_no2` (v102) | 0.8548 |
| E4 | Final single model v138 (larger evaluation, predict-0 = 0.9971) | 0.8483 |

**Per target, final single model v138**

| Target | Predict 0 | v138 | Skill vs zero |
|---|---|---|---|
| `t_ch4` | 1.0001 | 0.9988 | about 0% |
| `t_no2` | 0.9964 | 0.8915 | 10.5% |
| `t_co` | 0.9971 | 0.9869 | 1.0% |
| `t_aai` | 0.9988 | 0.5760 | 42.3% |
| `t_firms` | 0.9931 | 0.7882 | 20.6% |
| **Overall** | 0.9971 | **0.8483** | 14.9% |

**Public leaderboard score (V1)**

| Notebook version | Public LB score |
|---|---:|
| **Version 1 (V1)** | **1.01807** |

#### What worked and what did not

**Worked**

- Target-specific features and models instead of one recipe for all five targets.
- Dropping 130 whole-image columns for fire (gain of 0.005 to 0.007 in four separate site-grouped checks).
- Shrinking weak targets toward 0, and clipping fire at its floor.

**Did not pass the adoption rule**

- Bigger or differently tuned tree models, other blend recipes, stacking, and feeding one target's prediction into another.
- 15 weather interactions, residual hot-spot features (v11 to v14), normalized-difference families (v13), anisotropy features (v28), wind direction and chip-centre statistics.
- Extra shrinking or gating by model disagreement, and isotonic calibration.
- Dropping the same columns for `t_aai`, `t_no2` or `t_co`.

#### Limitations

- All searches reuse the same 81 sites, and held-out sites come from the same period as training. The protocol **cannot measure the shift to the later test period**.
- Methane and CO stay near zero skill. The models themselves expect very little (strong shrinkage, small prediction spread).
- The "place vs event" explanation for D1 fits the numbers but is **not proven**; no site-scrambling test was run.
- Two candidates that passed the local rule (W3 and E13) did not help on the public leaderboard.
- The physical reasons behind P1 and A2 are our motivation for choosing the features, not tested mechanisms.

#### How to run

1. Open the notebook on Kaggle and attach the competition data (`train.csv`, `test.csv`, `sample_submission.csv`, `images/`).
2. Keep `FAST = False` (the default). `FAST` is only a smoke-test switch.
3. Run all cells. Chip feature tables are cached, so later runs are much faster.
4. The notebook writes `submission.csv`, using the best candidate by held-out score, with the fire floor applied.

Dependencies: Python, NumPy, pandas, SciPy, scikit-learn, CatBoost, joblib (LightGBM and XGBoost are imported by the notebook).


### Version 2 (V2)

**Notebook:** `Site-Aware Satellite Prediction| V02.ipynb`

**Overview**

Version 2 (V02) introduces a site-aware modeling pipeline for predicting the five atmospheric targets in the OBSCURA competition. It includes image feature extraction, target-specific feature selection, model training, shrinkage optimization, and site-based validation.

The notebook uses only the competition data, with no external data or pretrained models.

| Public LB | Honest validation (unseen sites) | Predict-0 baseline |
|---|---|---|
| **1.01744** | ** 0.8505** overall MCRMSE | 0.9963 |

#### V2 Approach

The main steps of this pipeline are:

1. **Image Feature Extraction:** Extracts features from clear satellite image pixels, including band statistics, hot-pixel descriptors, and urban-texture features.
2. **Target-Specific Features:** Creates separate feature sets for each target and keeps the feature groups that perform better during validation.
3. **Model Training:** Uses Histogram Gradient Boosting (HGB), Ridge, CatBoost, SVR, and a two-stage high/low fire model.
4. **Prediction Shrinkage:** Applies a target-specific multiplier selected on a 0.05 grid using site-wise out-of-fold predictions. This keeps weak predictions closer to zero.
5. **Site-Based Validation:** Keeps complete sites together during validation to evaluate performance on unseen locations.
6. **Predefined Adoption Rule:** Accepts the random-subspace approach for NO2 only after it meets the predefined improvement and consistency requirements.

#### V2 Model of Each Target

| Target | Models | Additional Features |
|---|---|---|
| `t_ch4` | HGB + Ridge | None |
| `t_no2` | HGB + Ridge, 8 random-subspace copies each | v19 urban texture + P1 (texture × 1 / (wind + 1)) |
| `t_co` | HGB + Ridge | None |
| `t_aai` | HGB + Ridge | v16 brightness + A2 (solar radiation and temperature × surface features) |
| `t_firms` | Two-stage + Ridge + CatBoost, with an SVR variant | Hot-pixel feature families and D1 removal of 130 noisy columns |

#### V2 Validation Protocol

The pipeline uses site-based validation because rows from the same site can share similar environmental and surface characteristics.

- **Shrinkage Selection:** Uses 5-fold site-wise out-of-fold predictions, averaged over 8 random site partitions.
- **Half-Site Evaluation:** Selects settings on one half of the sites and evaluates them on the other half.
- **Repeated Comparisons:** Runs 8 partition sets × 20 half-site splits × 2 directions.
- **Adoption Rule:** The random-subspace change for `t_no2` must improve by at least 0.0012, win in at least 75% of runs, achieve the required improvement in both site halves, and perform better in at least 75% of partition sets.

#### V2 Results

**Honest validation (Overall MCRMSE)**

| Run | `t_ch4` | `t_no2` | `t_co` | `t_aai` | `t_firms` | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Predict-0 | 1.0001 | 0.9958 | 0.9960 | 0.9983 | 0.9915 | 0.9963 |
| Reference (v98) | 0.9998 | 0.9055 | 0.9859 | 0.5769 | 0.7913 | 0.8519 |
| **V02** | **0.9998** | **0.8988** | **0.9859** | **0.5769** | **0.7913** | **0.8505** |

The random-subspace copies for `t_no2` improved the reference score by 0.0013, performed better in 96% of the runs, and achieved improvements in all 8 partition sets.

Most of the improvement over the predict-0 baseline comes from `t_aai`, `t_firms`, and `t_no2`.

#### V2 Notes and Limitations

- The honest validation score (0.8505) and public leaderboard score (1.01744) are measured on different sites, so their absolute values cannot be compared directly.
- Shrinkage factors and honest validation are recomputed during every notebook run.
- The explanations for improvements from wind, urban texture, and hot pixels are hypotheses, not proven physical mechanisms.
- `t_ch4` and `t_co` remain close to zero predictions, with no reliable predictive signal identified.
- Validation results are estimates and do not guarantee private leaderboard performance.
- The repository shares the modeling approach and is not itself the final submission file or final model selection.

#### V2 Integrity

- Uses only the competition's training data.
- No external data or pretrained models are used.
- No test labels or leaderboard probing are used.
- The final sanity check compares candidate and reference predictions without using test labels.

#### V2 How to Run

1. Open the notebook on Kaggle and attach the OBSCURA competition dataset (`train.csv`, `test.csv`, `sample_submission.csv`, and `images/`).
2. Run all notebook cells.
3. Review the per-target errors and overall MCRMSE.
4. Check the label-free sanity check output (`GUARD: CLEAN`).
5. The notebook generates reference and candidate prediction files without overwriting `submission.csv`.

**Runtime:** Approximately 28 minutes for the first image-chip feature extraction and around 1.5 to 2 hours for the complete run. Later runs are faster because extracted features are saved.

**Dependencies:** Python 3, NumPy, pandas, SciPy, scikit-learn, CatBoost, joblib, and threadpoolctl.

---

### Version 3 (V3)

**Notebook file:** `satellite-based-atmospheric-prediction-v3(1).ipynb`

**Public leaderboard score:** **1.01633**

#### V3 Overview

Version 3 brings two complete prediction pipelines together in one notebook and combines their predictions into a final submission. Both pipelines are trained using the competition dataset, without depending on prediction files from separate notebooks.

The notebook contains the v14 pipeline, the updated v102 pipeline, and a final equal-weight blend.

#### V3 Part 1: v14 Prediction Pipeline

The first part combines satellite image features, environmental information, and target-specific model selection.

- **Data preparation:** Loads the competition data and creates additional weather-related features.
- **Satellite image features:** Builds two image feature sets from Sentinel-2 chips, using spectral bands, statistics, vegetation indices, band ratios, image texture, and spatial information.
- **Feature-set comparison:** Compares tabular-only and image-augmented feature sets, then selects a suitable feature set for each target.
- **Validation:** Uses site-based and regime-based validation folds to evaluate model performance across different groups of locations.
- **Model experiments:** Compares LightGBM variants, CatBoost, and MLP models using out-of-fold predictions.
- **Centered predictions:** Uses held-out predictions to estimate target-specific prediction adjustments.
- **Team pipeline:** Runs the v100 implementation, with the v99 fallback retained if v100 cannot complete or no new candidate meets the selection requirements. The team component uses HistGradientBoosting, Ridge, SVR, CatBoost, and a two-stage fire model in its experiments.

The v14 output is generated using the original target-specific weights and the fire prediction lower bound.

#### V3 Part 2: Updated v102 Pipeline

The second part integrates the updated v102 training pipeline directly into the notebook.

- **Additional image features:** Extracts spectral, hot-pixel, spatial, and texture features from the satellite chips.
- **Target-specific feature matrices:** Builds separate feature matrices for methane, nitrogen dioxide, carbon monoxide, aerosol index, and fire/flare.
- **Model training:** Uses HistGradientBoosting and Ridge as the main members, with CatBoost and a two-stage fire model for `t_firms`.
- **Fire feature pruning:** Applies the D1 feature-group removal strategy to `t_firms`, retaining the selected hot-pixel and related feature families.
- **NO2 and AAI treatment:** Uses 50/50 full-and-lean feature-matrix averages for `t_no2` and `t_aai`.
- **Validation and shrinkage:** Uses site-grouped folds and repeated half-site comparisons. Candidate changes are retained only when they meet the predefined improvement and consistency rules. Target-specific shrinkage factors are applied to the final predictions.

The notebook's recorded component-level validation reports the v100 team pipeline moving from 0.8549 to 0.8526 MCRMSE, and the v102 pipeline moving from 0.8602 to 0.8547 MCRMSE. These are held-out-site validation results, not public leaderboard scores.

#### V3 Final Blending

The final section combines the predictions from the two pipelines:

- **v14 pipeline:** 50% weight.
- **v102 pipeline:** 50% weight.

Before blending, the notebook checks the required columns, sample IDs, row alignment, and prediction values. It also applies the training minimum as the lower bound for Fire/Flare (`t_firms`).

The uploaded V3 notebook writes the final blended file as `submission.csv`.

#### V3 Results

| Result type | Score |
|---|---:|
| Public leaderboard (V3) | **1.01633** |

The held-out-site component validation figures above are reported separately from the public leaderboard score because they are measured on different validation data.

#### V3 How to Run

1. Open the V3 notebook on Kaggle and attach the OBSCURA competition data (`train.csv`, `test.csv`, `sample_submission.csv`, and `images/`).
2. Run the notebook cells in order so the v14 and v102 pipelines generate their prediction files.
3. Run the final blending section after both pipeline outputs are available.
4. Check that the final output file, `submission.csv`, has the required columns, matching sample IDs, and finite predictions.

---

### Version 4 (V4)

**Notebook file:** `predict-atmospheric-intelligence-from-satellite-v5.ipynb`  
**Version note:** The notebook's internal description says "fifth stage", but this notebook is documented as **V4**, as intended for this repository.

**Public leaderboard score:** **1.01575**

#### V4 Overview

Version 4 focuses on turning the 14-layer satellite image chips into numerical feature families and building target-specific prediction models. It combines image-derived information with the 29 supplied tabular features, then applies model selection, site-aware validation, and target-specific shrinkage.

The notebook uses the OBSCURA competition data and standard open-source libraries. It does not use external data or pretrained models.

#### V4 Feature Engineering

The notebook first loads the 14-layer Sentinel-2 chips and uses clear, valid pixels for image feature extraction. It then builds and caches several feature families:

- **v1 and v2:** Band means, spreads, percentiles, band ratios, vegetation and water indices, haze-style ratios, and texture descriptors.
- **v3, v4, and v7:** Bright SWIR pixels, hotspot clusters, cluster sizes, threshold-based pixel shares, and local contrast.
- **v16:** Brightness-threshold shares and hot-pixel groups, used especially for aerosol and fire-related features.
- **v17 and v23:** Smoothed hot-pixel descriptors and finer brightest-pixel ranks.
- **v19:** Urban-texture features such as edges, local standard deviation, and built-up index, used for the NO2 feature set.
- **Weather interactions:** Adds inverse-wind and texture interactions for NO2, and solar-radiation/temperature interactions with surface features for AAI.

The extracted image feature tables are cached so they can be reused in later runs.

#### V4 Target-Specific Models

The notebook constructs a separate feature matrix for each target rather than using one identical feature set for all five targets.

| Target | Feature setup | Model members |
|---|---|---|
| `t_ch4` | Base feature matrix | HGB + Ridge |
| `t_no2` | Base features with v19 urban texture and P1 inverse-wind interactions; random-subspace copies | HGB + Ridge random-subspace members |
| `t_co` | Base feature matrix | HGB + Ridge |
| `t_aai` | Base features with v16 brightness and A2 weather/surface interactions | HGB + Ridge |
| `t_firms` | Hot-pixel feature families with D1 removal of selected `img_`, `x_`, and other feature groups; 118 columns retained | Two-stage U75 fire model + Ridge + CatBoost |

The main HGB configuration uses 200 iterations, a 0.05 learning rate, depth 3, a minimum leaf size of 40, and L2 regularization of 1. Ridge uses median imputation, a quantile transform, and alpha 100. The CatBoost fire member uses depth 4, 250 iterations, learning rate 0.06, and L2 leaf regularization of 5.

The full run uses 8 bags for the final target predictions.

#### V4 Validation and Calibration

- **Site-grouped folds:** Keeps all rows from a site together when creating validation folds.
- **Shrinkage:** Uses target-specific factors: 0.438 for `t_ch4`, 0.944 for `t_no2`, 0.481 for `t_co`, and 1.000 for both `t_aai` and `t_firms`.
- **Time-aware calibration:** The notebook checks for a usable `rel_day` column before applying its time-aware adjustment. In the saved run, no usable `rel_day` column was available, so the stored factors were retained.
- **Candidate comparison:** The main and old-factor prediction files were identical in the saved run, as reported by the notebook's per-target difference check.

The notebook's performance-evaluation cell also displays an earlier unseen-site reference result of 0.8483 MCRMSE against a 0.9971 predict-0 baseline. That cell explicitly labels the figures as coming from an earlier evaluation run, not a result recomputed in that cell.

#### V4 Results

| Result type | Score |
|---|---:|
| Public leaderboard (V4) | **1.01575** |

The public leaderboard score is kept separate from the earlier validation reference shown inside the notebook.

#### V4 How to Run

1. Open the V4 notebook on Kaggle and attach the OBSCURA competition data (`train.csv`, `test.csv`, `sample_submission.csv`, and `images/`).
2. Run the notebook cells in order. The first full run extracts the image feature families and saves their feature tables for reuse.
3. Review the site-based validation, stored shrinkage factors, and time-column check.
4. The inference section writes `submission_v03_main.csv` and `submission_v03_oldfactors.csv`. In the saved run, these two files were identical because the time-aware calibration branch was not used.


## 4. Team and rules

**Team:** Obscura Nexus Quartet (Maria Nadeem, Mehak Iftikhar, Anila Bukhari, Maria Aqdas)

We used competition data only: no outside satellite, weather, air-quality, methane, fire or elevation data. We did not try to identify facilities, locations or dates, and we did not probe the leaderboard. All libraries are open source and trained on competition data only. No pretrained model is used in any submission.
