# Core model-development and validation code

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25369245.svg)](https://doi.org/10.5281/zenodo.25369245)

Public software release: **v1.0.0** (18 December 2026).

This package contains the core Python code supporting the prognostic-model
development and validation reported in the revised manuscript on overall survival
after a solid second primary malignancy (SPM) in survivors of oral squamous cell
carcinoma.

## Scope

Included analyses:

1. leakage-controlled 5-outer/3-inner nested cross-validation of four prespecified
   full-predictor survival models;
2. the prespecified model-selection rule separating interpretable models from
   black-box machine-learning models;
3. fitting of the locked 10-domain ridge Cox model in the development cohort;
4. fixed temporal validation and small independent single-center external
   validation;
5. Harrell C, Uno C, time-dependent AUC, Brier score, integrated Brier score,
   calibration, follow-up support, exploratory DCA, and risk stratification;
6. export of locked coefficients, transformation parameters, baseline survival,
   risk cut points, and aggregate validation results.

Raw-data extraction, SPM identification, and hospital-record preprocessing are not
included. Those workflows use data governed by the SEER Research Data Agreement or
protected hospital records. The shared code begins with de-identified,
analysis-ready cohorts using the harmonized variables in `CODEBOOK.md`.

## Locked settings

- Python: 3.12.13 (64-bit)
- Random seed: 20260813
- Development cohort: SPM diagnosis in 2000-2013, n=4,485, deaths=3,818
- Temporal validation: SPM diagnosis in 2014-2018, n=3,264, deaths=2,186
- External validation: n=62, deaths=34
- Nested cross-validation: 5 outer folds and 3 inner folds
- Final model: 10-domain ridge Cox
- Ridge penalizer: 0.01
- Prediction horizons: 12, 36, and 60 months
- Validation bootstrap replicates: 500

## Files

- `code/model_common.py`: locked predictors, coding, transformations, models, and metrics.
- `code/01_nested_candidate_models.py`: nested cross-validation and model selection.
- `code/02_fit_validate_locked_model.py`: final fit, temporal validation, and external validation.
- `code/03_verify_reproduced_results.py`: numerical comparison with the locked aggregate references.
- `run_reproducibility_check.py`: one-command full rerun and verification.
- `data_templates/`: header-only input templates; no patient data are included.
- `model/`: locked coefficients and baseline survival from the manuscript analysis.
- `reference_results/`: aggregate results reported in the revised manuscript.

This release focuses on development and validation of the full-predictor candidate
models and the locked ridge Cox model. Comparator-specific Minimal Cox fitting code
is not included.

## What the code can do

Given three authorized, analysis-ready cohort files that follow `CODEBOOK.md`, the
released code can:

1. validate the required variables, category levels, cohort sizes, and event counts;
2. run leakage-controlled 5-outer/3-inner nested cross-validation for ridge Cox,
   elastic-net Cox, random survival forest, and XGBoost survival-AFT models;
3. apply the prespecified selection rule separating interpretable models from
   black-box models;
4. fit the locked 10-domain ridge Cox model and export its 29 encoded coefficients,
   standardization parameters, risk cut points, and baseline survival;
5. calculate 1-, 3-, and 5-year survival predictions in the fixed temporal and
   external validation cohorts;
6. calculate Harrell C, Uno C, IPCW time-dependent AUC, Brier scores, integrated
   Brier score, calibration measures, follow-up support, exploratory DCA, and risk
   stratification summaries; and
7. compare regenerated aggregate results against the locked manuscript references
   and fail if a numerical difference exceeds the stated tolerance.

## What the code cannot do

The public package does not extract cases from SEER, identify independent SPMs from
raw registry events, clean hospital workbooks, or harmonize raw clinical records.
It cannot reproduce patient-level estimates without separately authorized
analysis-ready inputs. It does not estimate causal treatment effects and must not
be used to select treatment for an individual patient. Comparator-specific Minimal
Cox fitting code is also outside the scope of this release.

## Running the code

### Installation

Python 3.12 is required. Create an isolated environment and install the locked
dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The manuscript target environment is Python 3.12.13 (64-bit). The independent
release audit used Python 3.12.16 with the same locked analytical package
versions and reproduced the locked numerical results.

Create a private data directory containing `development.csv`,
`temporal_validation.csv`, and `external_validation.csv` using the templates.

PowerShell example:

```powershell
$env:ORAL_SPM_DATA_DIR = "D:\private\oral_spm_analysis_data"
$env:ORAL_SPM_OUTPUT_DIR = "D:\private\oral_spm_outputs"
python code\01_nested_candidate_models.py
python code\02_fit_validate_locked_model.py
python code\03_verify_reproduced_results.py
```

Alternatively, run the complete workflow with one command:

```powershell
python run_reproducibility_check.py
```

The verification step checks the four-model nested-CV summary, the selected model,
all temporal and external validation estimates and 95% confidence intervals, the
29 fitted coefficients, standardization parameters, risk cut points, and baseline
survival against the locked reference files. The default 500 bootstrap replicates
are required for a full reference match.

Set `ORAL_SPM_BOOTSTRAPS` only for a temporary computational test. Manuscript
results use 500 replicates.

All standardization is estimated in the relevant training data. Within nested
cross-validation, hyperparameter selection is restricted to inner-training folds.
The temporal and external cohorts are not used for predictor selection,
hyperparameter tuning, coefficient fitting, baseline-survival estimation, or
risk-cutoff selection.

## Data availability and privacy

No SEER or hospital patient-level data, direct identifiers, medical-record numbers,
telephone numbers, or free-text clinical notes are included. SEER data must be
obtained independently under the applicable SEER Data Use Agreement. Hospital data
remain restricted by ethics and privacy requirements.

The external cohort is a small independent single-center validation cohort.
Calibration, DCA, and risk-group findings in this cohort should be interpreted as
exploratory rather than confirmatory.

## Citation

Please cite the archived Zenodo software record for the exact version used:
Liu, Z. *Core model-development and validation code for survival prediction after
second primary malignancy in oral squamous cell carcinoma* (Version 1.0.0).
Zenodo. https://doi.org/10.5281/zenodo.25369245 (2026). Citation metadata are
provided in `CITATION.cff` and `.zenodo.json`.

## License

The source code is released under the MIT License. The license applies to the
code only. It does not grant permission to redistribute SEER data, hospital
records, or any other restricted patient-level data.

## Contact and reporting issues

Questions about the scientific analysis should be directed to the manuscript
authors. Reproducibility issues should include the operating system, Python
version, installed package versions, executed command, and the complete error
message. Do not attach patient-level data to a public issue.
