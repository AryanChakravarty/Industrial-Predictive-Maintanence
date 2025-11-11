## Predictive Maintenance Results Report (Concise)

### 1) Overview
- Dataset: Factory Sensor Simulator (500k rows)
- Target (classification): `Failure_Within_7_Days`
- Primary model: Logistic Regression (no-leak features), tuned by F1
- Artifacts directory: `results/`

### 2) Primary Model (Logistic Regression, no-leak)
- Tuned threshold: see `results/models/best_threshold.json`
- Saved model: `results/models/best_model.joblib`
- Test metrics @ tuned threshold (from `results/metrics/primary_threshold_metrics.json`):
  - Accuracy ≈ 0.962
  - Precision ≈ 0.655
  - Recall ≈ 0.785
  - F1 ≈ 0.714
  - Average Precision (PR AUC) ≈ 0.746
- Confusion Matrix (tuned): `results/visualizations/cm_log_reg_tuned.png`
- Standard Confusion Matrix: `results/visualizations/cm_log_reg.png`

Interpretation:
- Model emphasizes catching failures (recall ~0.79) with reasonable precision (~0.66), a good trade-off for maintenance scheduling.

### 3) Baseline Comparisons (No-leak)
- Decision Tree: Acc ~0.931, F1 ~0.621 (balanced weights)
- Random Forest: Acc ~0.927, F1 ~0.616
- Linear SVC: Acc ~0.953, F1 ~0.697
- Full metrics JSON: `results/metrics/classification_metrics.json`

Note: Initial 1.00 scores were due to leakage; resolved by dropping future-leaning fields.

### 4) Leakage Audit (Evidence)
- Dropped by default during training: `Remaining_Useful_Life_days`, `Error_Codes_Last_30_Days`, `Last_Maintenance_Days_Ago`, `AI_Override_Events`
- Audit metrics (RF without leak features): see `results/metrics/leakage_audit_metrics.json`
  - Shows realistic performance (Acc ≈ 0.927, Precision ≈ 0.449, Recall ≈ 0.977, F1 ≈ 0.616, ROC-AUC ≈ 0.981)

Conclusion: Use no-leak training for reporting and deployment.

### 5) Cross-Validation (Robustness)
- Random Forest 5-fold CV (on combined set): `results/metrics/rf_cv_report.json`
  - F1 mean ≈ 0.613 (±0.004)
  - ROC-AUC mean ≈ 0.980 (±0.001)
  - PR-AUC mean ≈ 0.696 (±0.005)

### 6) Curves and Visuals
- ROC / PR Curves (per model, if available probability): `results/visualizations/*_roc.png`, `*_pr.png`
- Confusion Matrices: `results/visualizations/cm_*.png`
- Feature Importance (RF): `results/visualizations/rf_feature_importance_top30.png`
- SHAP (RF):
  - Summary bar: `results/visualizations/shap_summary_bar_top30.png`
  - Beeswarm: `results/visualizations/shap_beeswarm_top30.png`
  - Dependence (top 3): `results/visualizations/shap_dependence_*.png`

Key signals (typical):
- Higher `Operational_Hours`, `Vibration_mms`, and `Temperature_C` associate with higher failure risk.

### 7) Per-Machine-Type Performance
- Report: `results/metrics/per_machine_type_report.json`
- Use to identify machine types with lower precision/recall; target process changes or specialized thresholds.

### 8) Inference
- CLI: `python 03_infer.py --model results/models/best_model.joblib --input_csv <your_data.csv> --output_csv results/predictions.csv`
- Output columns: `prediction` (0/1), `score` (probability), `at_risk` (uses tuned threshold if found)

### 9) Recommendations / Next Steps
- If higher precision is needed, increase threshold (e.g., ≥0.95) and report new confusion matrix and business impact.
- Add cost/benefit analysis (false alarm vs. missed failure) to select operating point.
- Optionally train a parallel RUL regression model for `Remaining_Useful_Life_days` (on a separate, non-leaky feature set) to provide maintenance lead-time estimates.
- Package a Kaggle notebook mirroring this pipeline for sharing and reproducibility.

### 10) Reproducibility
- All code: `01_data_exploration.py`, `02_preprocess_and_train.py`, `03_infer.py`
- Timeline of phases and outcomes: `timeline.md`

This report summarizes key outcomes and points to artifacts for quick review and presentation.



