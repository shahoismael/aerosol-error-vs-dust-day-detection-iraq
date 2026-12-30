# aerosol-error-vs-dust-day-detection-iraq

[![DOI (all versions)](https://zenodo.org/badge/DOI/10.5281/zenodo.24051854.svg)](https://doi.org/10.5281/zenodo.24051854)
[![DOI v2.0.2](https://img.shields.io/badge/DOI%20v2.0.2-10.5281%2Fzenodo.24862886-blue)](https://doi.org/10.5281/zenodo.24862886)
[![GitHub release](https://img.shields.io/github/v/release/shahoismael/aerosol-error-vs-dust-day-detection-iraq)](https://github.com/shahoismael/aerosol-error-vs-dust-day-detection-iraq/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Citation](https://img.shields.io/badge/Cite-CITATION.cff-green)](CITATION.cff)
[![Data: MODIS](https://img.shields.io/badge/Data-MODIS%20AOD-informational)](https://doi.org/10.5067/MODIS/MOD08_D3.061)
[![Data: ERA5](https://img.shields.io/badge/Data-ERA5-informational)](https://doi.org/10.24381/cds.adbb2d47)
[![Data: CAMS](https://img.shields.io/badge/Data-CAMS-informational)](https://doi.org/10.24381/04a0b097)
[![Data: NOAA ISD](https://img.shields.io/badge/Data-NOAA%20ISD-informational)](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database)
[![Last commit](https://img.shields.io/github/last-commit/shahoismael/aerosol-error-vs-dust-day-detection-iraq)](https://github.com/shahoismael/aerosol-error-vs-dust-day-detection-iraq/commits)

Analysis code for the article *Satellite AOD Error Misranks Machine-Learning and Operational Dust Forecasts at Iraqi Stations*.

Day-ahead forecasts of aerosol optical depth (AOD) over the area that holds 51 weather stations in Iraq are scored twice on the same days: against the MODIS retrieval, and against blowing dust reported by the station observers. The forecasts are the archived CAMS day-ahead forecast, the CAMS reanalysis, three statistical models (ridge regression, random forest, gradient boosting), climatology and persistence.

On the 780 test days of 2021–2023 (123 dust days), the CAMS reanalysis, which assimilates MODIS AOD, had an RMSE of 0.101 and a Heidke skill score (HSS) of 0.062. The CAMS day-ahead forecast had an RMSE of 0.181 and an HSS of 0.191. The three statistical models beat the reanalysis on HSS after Holm correction, and none differed from the day-ahead forecast.

## What is here

Analysis code and download scripts only. No data, results or manuscript. Every input is public and free, so the study can be rebuilt from source.

```
code/      analysis pipeline, stages S0 to S15
datasets/  download scripts and instructions, one folder per source
```

## Data sources

All open, all free, none redistributed here.

| Source | Product | Access | Dataset DOI |
|---|---|---|---|
| MODIS Terra | MOD08_D3 C6.1, AOD 550 nm (Dark Target and Deep Blue combined), area averaged over the station box | NASA Giovanni | 10.5067/MODIS/MOD08_D3.061 |
| MODIS Aqua | MYD08_D3 C6.1, same variable and box | NASA Giovanni | 10.5067/MODIS/MYD08_D3.061 |
| OMI | OMAERUVd v003, UV aerosol index, area averaged | NASA Giovanni | 10.5067/Aura/OMI/DATA3003 |
| ERA5 | pressure levels (550, 750, 850, 950, 1000 hPa) and single levels, 12:00 UTC | Copernicus Climate Data Store | 10.24381/cds.bd0915c6, 10.24381/cds.adbb2d47 |
| CAMS EAC4 reanalysis | total and dust AOD 550 nm, 12:00 UTC | Copernicus Atmosphere Data Store | 10.24381/d58bbf47 |
| CAMS global forecasts | total and dust AOD 550 nm, started 12:00 UTC, 24 h lead (2018–2023); started 00:00 UTC (2021–2023, sensitivity only) | Copernicus Atmosphere Data Store | 10.24381/04a0b097 |
| NOAA ISD | station observations with present weather and visibility | NCEI, no account needed | none |
| Natural Earth | 1:10m land, lakes, rivers, coastline, admin 0 and admin 1 (maps only) | naturalearthdata.com, or downloaded by cartopy | none |

**Target and reference area (station box):** 33–37.5° N, 41–46° E. All 51 stations used lie in 33.10–37.13° N, 41.02–45.95° E. MODIS, the CAMS reanalysis and the CAMS forecast are averaged over this box.

**Predictor area:** 30–40° N, 38–50° E, for the ERA5 meteorology only.

**Period:** 1 January 2003 to 31 December 2024 (8036 days).

## Pipeline

Run in order from the repository root. Each stage writes to `results/`, `tables/` or `figs/` and reads only what earlier stages wrote.

| Stage | Purpose |
|---|---|
| `s0_inventory.py` | completeness and missingness per source |
| `s1_build_daily.py` | daily table: MODIS target and CAMS reanalysis over the station box, ERA5 predictors, Terra and Aqua merge, lags |
| `s1b_cams_forecast.py` | CAMS day-ahead forecasts over the station box, by valid date |
| `s2_dust_events.py` | dust events from WMO present-weather codes, denominator conditioned on filing stations |
| `s2b_kurdistan_index.py` | event index restricted to the 12 Kurdistan Region stations (descriptive) |
| `s3_baselines.py` | climatology, persistence, CAMS reanalysis and CAMS forecast |
| `s4_models.py` | ridge regression, random forest, gradient boosting, tuned by time-blocked cross-validation; block-bootstrap RMSE intervals |
| `s5_event_eval.py` | event verification with thresholds fixed on validation (HSS-maximising and frequency-matched rules); threshold stability; block-bootstrap HSS intervals |
| `s6_ablation.py` | grouped permutation importance and seasonal error |
| `s7_robustness.py` | Terra or Aqua alone, OMI check, like-for-like comparison with the CAMS reanalysis |
| `s8_paired_tests.py` | paired moving-block bootstrap; Holm adjustment for the three models against the CAMS forecast and the CAMS reanalysis, under both threshold rules |
| `s9_figures.py --tables-only` | Tables 1 to 4 (run without the flag to also draw the legacy figure set) |
| `s10_duhok_panel.py` | descriptive panel for Duhok governorate |
| `s11_compute_cost.py` | processor time, memory and energy of each model |
| `s12_calibration_check.py` | threshold placement against discrimination |
| `s13_label_sensitivity.py` | the random forest against the CAMS forecast and the CAMS reanalysis under 15 event-label definitions |
| `s14_journal_figures.py` | journal figures, PNG only |
| `s15_reporting_numbers.py` | reporting-record numbers quoted in the text; fixed-station panels and network composition |
| `s16_forecast_ranking_tests.py` | paired HSS and RMSE tests among the forecasts (CAMS day-ahead vs persistence, climatology, models, reanalysis) |
| `s17_bias_decomposition.py` | bias, correlation and validation-recalibrated RMSE of the CAMS products |

## Reproducing

Tested on Windows 11 with Python 3.11.9 and the exact versions in `requirements.txt`. Refitting the models under other versions of NumPy, scikit-learn or the operating system can change the gradient boosting and random forest predictions slightly, and the event scores with them.

```
git clone https://github.com/shahoismael/aerosol-error-vs-dust-day-detection-iraq.git
cd aerosol-error-vs-dust-day-detection-iraq
pip install -r requirements.txt
```

Paths resolve to the repository root. To keep results elsewhere, set `ICIEAHS_ROOT`; to keep the raw data elsewhere, set `ICIEAHS_DATA` (PowerShell: `$env:ICIEAHS_DATA = "D:\path\to\project"`).

Create the free accounts listed in `datasets/`, run the download scripts, then the pipeline (PowerShell):

```
foreach ($s in "s0_inventory","s1_build_daily","s1b_cams_forecast","s2_dust_events","s2b_kurdistan_index","s3_baselines","s4_models","s5_event_eval","s6_ablation","s7_robustness","s8_paired_tests","s10_duhok_panel","s11_compute_cost","s12_calibration_check","s13_label_sensitivity","s14_journal_figures","s15_reporting_numbers","s16_forecast_ranking_tests","s17_bias_decomposition") { python "code\$s.py" }
python code\s9_figures.py --tables-only
```

`s4_models.py` saves its tuning results as it goes; if interrupted, run it again and it resumes.

Credentials live in your home directory, never in the repository; `.gitignore` excludes them with all data and generated output. Seeds are fixed at 20260809, and every table and figure is generated from the result files at run time.

## Method notes

**Splits are by time.** Train 2003–2017, validate 2018–2020, test 2021–2024. Comparisons that include CAMS use the days all forecasts share, 2021–2023.

**Tuning is time-blocked.** Hyperparameters are chosen by forward-chaining cross-validation over the years 2013–2017 inside the training period, with a 7-day gap before each fold year. Validation and test years are never seen during tuning.

**The real forecast is the reference.** The CAMS day-ahead forecast was issued the day before the target day (started 12 UTC, valid 12 UTC on the target day). The CAMS reanalysis assimilates MODIS AOD, the target itself, so it is reported but is not a forecast.

**The primary event score is the Heidke skill score.** The critical success index is reported as a secondary score. Each forecast's event threshold is fixed on the validation years, by maximising HSS and, as a check, by matching the forecast event frequency to the observed one.

**The event denominator counts only filing stations.** The share of reporting stations that file a present-weather group fell from 94.1% in 2005 to 34.2% in 2024. A dust day needs at least three filing stations and at least a quarter of them reporting blowing dust (codes 07, 08, 09, 30 to 35).

**Uncertainty respects persistence.** All intervals and paired tests use a moving-block bootstrap with 7-day blocks and 5000 replicates.

**OMI is used only where it is valid.** Its yearly correlation with the target falls after 2012, consistent with the row anomaly, so it enters no model and serves only as a 2004–2012 check.

## Citation

If you use this code, please cite the article and this software: Hassen, S.I. aerosol-error-vs-dust-day-detection-iraq, version 2.0.2 (https://doi.org/10.5281/zenodo.24862886); Zenodo, 2026. All versions: https://doi.org/10.5281/zenodo.24051854 (see `CITATION.cff`).

## Licence

MIT for the code. The underlying data carry their own terms; cite the providers.
