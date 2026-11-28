# A1–A3: AI method choice and evaluation

We compared three fixed model configurations for the same task: predict the residual absorbed shortwave radiation beyond one-bounce physics. All use the same nine geometric/physical features, physical floor and energy-budget guard. Ridge and random forest were fitted on 74,952 synthetic training rows; the packaged histogram gradient-boosting model was evaluated unchanged. Evaluation covers 24 scenarios on four held-out dates and an alternate ray seed, with the same 88-building geometry. Each row of the results CSV is a scenario-level mean absolute error; the reported numbers are averages across scenarios.

| Model | Mean MAE (W/m²) | Wall MAE (W/m²) |
|---|---:|---:|
| Packaged gradient boosting | 0.631828 | 0.650798 |
| Random forest (40 trees) | 0.648296 | 0.666204 |
| Scaled ridge regression | 0.800098 | 0.798491 |

Gradient boosting achieved approximately 21% lower overall MAE than ridge and 2.5% lower than this fixed random forest configuration. This supports keeping the existing gradient-boosted residual model for the research comparison, not a universal claim that gradient boosting is best. The comparison is retrospective on the original synthetic holdout and does not constitute a new blind selection experiment. The residual design is also better than one-bounce physics (2.748 W/m²), but three-bounce physics (0.131 W/m²) is more accurate than the AI; converged physics remains the default for financial retrofit screening. Speed advantage, unseen-city performance and field accuracy remain unverified. The original 3D explorer also contains the existing AI radiation and reflection hotspot specialists.

Evidence: `ai_model_comparison.json`, `ai_model_comparison_SIMULATED.csv`, `../../outputs/intervention_upgrade/hybrid_report.json`. Reproduce from repository root: `python benchmark_model_choices.py` (uses the trusted packaged model artifact; does not overwrite it).
