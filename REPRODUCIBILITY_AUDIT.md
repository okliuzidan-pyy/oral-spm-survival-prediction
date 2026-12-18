# Computational reproducibility audit

Audit date: 16 December 2026

## Scope

The released code was executed end to end with the locked de-identified,
analysis-ready development, temporal-validation, and external-validation
cohorts. The patient-level files were kept outside this release package.

## Input locks

| Cohort | n | Deaths | Local SHA-256 |
|---|---:|---:|---|
| Development | 4,485 | 3,818 | 72a3d1b85656ae765af86ec10fdfac225dc9665560b1689e6bef3f92c9aa352f |
| Temporal validation | 3,264 | 2,186 | 04590267ba331680f8bd48bc5df6a55bbf788973683532560651d1f4013ebf42 |
| External validation | 62 | 34 | 7a114a83ce5816102b547a337400a2259cec029748a2ed7eee72f15984d8417f |

These hashes identify the local model-ready test inputs only. They do not make
the restricted SEER or hospital data publicly redistributable.

## Executed workflow

1. Loaded and validated all required fields, category levels, sample sizes, and
   event counts.
2. Ran the complete 5-outer/3-inner nested cross-validation for the four
   released full-predictor candidate models.
3. Refit the locked ridge Cox model with penalizer 0.01 in the development
   cohort.
4. Recomputed temporal and external validation with 500 bootstrap replicates.
5. Compared regenerated results with the locked aggregate references using
   code/03_verify_reproduced_results.py.

## Verification result

Overall status: **PASS**

| Component | Result | Maximum absolute difference |
|---|---|---:|
| Four-model nested-CV summary | PASS | 3.3611e-17 |
| Selected final model | Ridge clinical Cox | not applicable |
| Validation point estimates and 95% CIs | PASS | 0.0 |
| 29 locked coefficients | PASS | 0.0 |
| Standardization parameters and risk cut points | PASS | 0.0 |
| Baseline survival | PASS | 0.0 |

The black-box XGBoost survival-AFT model improved mean outer-fold Harrell C by
0.004988 compared with ridge Cox, below the prespecified 0.01 threshold. Ridge
Cox remained the selected final model.

## Environment used for the audit

- Python 3.12.16, 64-bit, on Windows 10
- pandas 2.3.3
- NumPy 2.4.2
- SciPy 1.18.0
- scikit-learn 1.9.0
- lifelines 0.30.3
- scikit-survival 0.28.0
- XGBoost 3.4.0
- statsmodels 0.14.6
- Random seed 20260813

The manuscript target environment is Python 3.12.13. The audit runtime used
Python 3.12.16 with the same locked analytical package versions and reproduced
all locked numerical results within the stated tolerance.

## Leakage controls confirmed

- Standardization was fitted only on the relevant training data.
- Inner folds alone selected hyperparameters within each outer fold.
- Outer-fold test patients did not participate in preprocessing or tuning.
- Temporal and external cohorts were not used for predictor selection, tuning,
  coefficient estimation, baseline-survival estimation, or risk-cutoff selection.
- The external cohort did not influence the final model choice.

## Re-run command

After providing the three private model-ready cohort files through the
environment variables documented in README.md, run:

    python run_reproducibility_check.py

This command reruns both analysis scripts and fails with a nonzero exit status if
any locked aggregate result exceeds the numerical tolerance.
