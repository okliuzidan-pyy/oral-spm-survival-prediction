# Package audit

Audit date: 16 December 2026

- Python syntax compilation: passed for all four code files and the root runner.
- Minimal Cox implementation scan: passed; no Minimal Cox fitting, feature-matrix,
  hyperparameter, or reference-result code remains.
- Candidate-model code now covers four full-predictor models: ridge Cox, elastic-net
  Cox, random survival forest, and XGBoost survival-AFT.
- Locked model JSON parsing: passed; 29 encoded coefficients present.
- Direct-identifier and telephone-number pattern scan: passed.
- Author-specific local path scan: passed.
- Raw or patient-level SEER data: absent.
- Raw or patient-level hospital data: absent.
- Input templates: headers only.
- Aggregate reference results: included.
- Full real-data nested cross-validation: passed for all four included candidates.
- Full final-model rerun: passed with 500 bootstrap replicates.
- Numerical reference verification: passed at absolute tolerance 1e-10.
- Candidate-model maximum absolute difference: 3.37e-17.
- Validation estimates and 95% confidence intervals: exact numerical match.
- Locked coefficients, standardization parameters, risk cut points, and baseline
  survival: exact numerical match.
- Final selected model: Ridge clinical Cox, unchanged.

The analysis-ready patient-level cohorts are intentionally not included. Exact
reproduction of manuscript estimates requires authorized access to those cohorts.
The local verification used de-identified model-ready copies stored outside the
release folder; only their cryptographic hashes are documented in the audit.
