# Privacy and release audit

- Raw SEER data: not included.
- Patient-level hospital data: not included.
- Names, telephone numbers, medical-record numbers, and free text: not included.
- Input CSV files: header-only templates.
- Patient-level predictions from the manuscript analysis: not included.
- Aggregate results for the four full-predictor candidate models and the locked
  validation analyses: included.
- Locked model coefficients and baseline survival: included.
- Random seed, hyperparameter grids, transformations, and category levels: included.
- Model scripts use relative paths or environment variables; no local absolute path is required.
- Comparator-specific Minimal Cox implementation and result rows: not included.

Before public deposition, the authors should add a verified repository URL or DOI.
