# Model-input codebook

The code starts after cohort construction and variable harmonization. Every input
row represents one patient and contains no direct identifier.

| Variable | Definition and permitted values |
|---|---|
| SPM_age | Age in years at SPM diagnosis; numeric. The model uses `(age-65)/10`. |
| Latency_months | Months from primary oral cancer to SPM; numeric and non-negative. The model uses `log2(months+1)`. |
| OS_time | Months from SPM diagnosis to death or last follow-up; numeric. Values below 0.5 are set to 0.5. |
| OS_event | 1=death from any cause; 0=alive/censored. |
| Sex | Male; Female. |
| Race_model | White; Black; Asian or Pacific Islander; Other/Unknown. |
| Marital_model | Married; Single; Other. |
| Primary_site_group | Tongue; Floor of Mouth; Gum/other mouth; Lip. |
| Primary_stage_recode | Localized; Regional; Distant; Unknown. |
| SPM_site_model | Head and neck; Lung and respiratory system; Prostate; Other digestive system; Urinary tract and kidney; Skin; Esophagus; Breast; Other/rare solid tumor. |
| SPM_grade_group | Well differentiated / low grade; Moderately differentiated / intermediate grade; Poorly differentiated / high grade; Undifferentiated / anaplastic; Other / unknown. |
| SPM_stage_recode | Localized; Regional; Distant; Unknown. |

Reference categories are the first value listed for each categorical predictor.
The final ridge Cox model and the other full-predictor candidate models use all ten
prespecified predictor domains. This release does not include comparator-specific
Minimal Cox fitting code.
