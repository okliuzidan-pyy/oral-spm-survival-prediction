# Public release audit

Audit date: 18 December 2026

## Software creator and license

- Sole software creator in `CITATION.cff` and `.zenodo.json`: Zimin Liu.
- Software license: MIT.
- No unverified ORCID identifier is included.

## Full computational recheck

The public code was executed end to end against the three locked, de-identified,
analysis-ready cohorts held outside the release directory.

- Development cohort: 4,485 patients, 3,818 deaths.
- Temporal validation cohort: 3,264 patients, 2,186 deaths.
- External validation cohort: 62 patients, 34 deaths.
- Nested cross-validation: 5 outer folds and 3 inner folds.
- Validation bootstrap replicates: 500.
- Four-model nested-CV comparison: PASS.
- Maximum absolute difference from the locked candidate-model references:
  3.361026734705064e-17.
- Selected model: Ridge clinical Cox.
- Validation comparison: PASS; 20 metric rows, maximum absolute difference 0.0.
- Locked model comparison: PASS; 29 coefficients, maximum absolute difference 0.0.
- Overall reproducibility status: PASS at absolute tolerance 1e-10.

## Privacy and content audit

- No SEER patient-level data are included.
- No hospital patient-level data are included.
- The three cohort CSV templates contain one header row and no patient records.
- No names, medical-record numbers, identification numbers, dates of birth,
  telephone numbers, free-text clinical notes, credentials, access tokens, private
  keys, or local author-specific paths are included.
- No Excel, Stata, SAS, SPSS, database, pickle, Parquet, Feather, or other
  patient-data file types are included.
- Patient-level predictions and out-of-fold patient records are not included.
- Included CSV files outside `data_templates/` contain only baseline survival or
  aggregate locked reference results.

## Release conclusion

The package is suitable for public GitHub and Zenodo deposition after final visual
review of the record metadata. Publication of the software does not authorize
redistribution of SEER or hospital data.
