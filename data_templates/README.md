# Analysis-ready input data

Copy the three CSV templates into a private directory and populate them with the
de-identified, analysis-ready cohorts. Do not place patient-level data in a public
repository. Point the scripts to that private directory with `ORAL_SPM_DATA_DIR`.

Expected locked cohort sizes and events are:

| File | n | deaths |
|---|---:|---:|
| development.csv | 4,485 | 3,818 |
| temporal_validation.csv | 3,264 | 2,186 |
| external_validation.csv | 62 | 34 |

Required columns are defined in `CODEBOOK.md`. Source identifiers are neither
required nor read by the code.
