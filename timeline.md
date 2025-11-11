## Project Timeline: Predictive Maintenance (Industrial IoT)

### Phase 0 — Environment Setup (Completed)
- What: Installed Python 3.8, pip libs (pandas, numpy, scikit-learn, matplotlib, seaborn, shap). Skipped Jupyter locally due to Windows packaging issue; proceeding with .py scripts.
- Why: Provide a stable, reproducible foundation to run data science workflows.
- How: Verified imports via `test.py` and installed libraries individually to avoid jupyter-related errors.
- Outcome: Local ML environment operational.

### Phase 1 — Dataset Acquisition & Structure (Completed)
- What: Selected Factory Sensor Simulator dataset (500k rows, rich sensors + targets). Organized project folders (`data/raw`, `data/processed`, `results/...`).
- Why: Large, realistic synthetic data supports classification (`Failure_Within_7_Days`) and RUL regression; aligns with project objectives.
- How: Placed `factory_sensor_simulator_2040.csv` under `data/raw/` and created standard folders.
- Outcome: Data ready for EDA and modeling.

### Phase 2 — Exploratory Data Analysis (Completed)
- What: Ran `01_data_exploration.py` to inspect schema, missingness, target imbalance, and distributions.
- Why: Understand data quality, feature ranges, and potential leakage risks before modeling.
- How: Sampled 100k for speed; plotted histograms, correlations, target distribution, and machine-type frequencies.
- Outcome: Identified heavy missing optional features, class imbalance (~6% positives), and candidate leakage features.

### Phase 3 — Baseline Modeling Pipeline (Completed)
- What: Created `02_preprocess_and_train.py` with: preprocessing (imputation + scaling + OHE), stratified split, class balancing, and training 3 models (DecisionTree, RandomForest, LinearSVC).
- Why: Establish a robust, reproducible baseline across multiple algorithms.
- How: ColumnTransformer + Pipelines; saved models, metrics JSON, confusion matrices, ROC/PR curves.
- Outcome: Very high scores for trees, indicating potential leakage or trivially separable features; LinearSVC revealed imbalance effects.

### Phase 4 — Explainability & Feature Attribution (Completed)
- What: RandomForest feature importance and SHAP summary (bar, beeswarm) + dependence plots.
- Why: Provide interpretable insights into drivers of predicted failures.
- How: TreeExplainer on a sample of transformed features; exported visuals under `results/visualizations`.
- Outcome: Visual explanations ready for report; dependence plots generated for top features.

### Phase 5 — Advanced Validation & Robustness (In Progress)
- What: Added logistic regression with probability outputs and decision-threshold tuning; 5-fold stratified CV; leakage audit retraining without suspicious features; per-machine-type breakdown.
- Why: Avoid over-optimistic results, mitigate leakage, and present operationally meaningful metrics.
- How: Threshold tuning via PR curve (max F1), CV via StratifiedKFold, audit by dropping RUL/maintenance-like fields, group metrics by `Machine_Type`.
- Outcome: Will review updated metrics/plots after the next run to finalize findings.

### Phase 6 — Primary Model Selection & Deployment Prep (Completed)
- What: Made Logistic Regression the primary classifier using no-leak features; tuned decision threshold by F1; persisted `best_model.joblib` and `best_threshold.json`; updated inference to auto-apply threshold and emit `at_risk`.
- Why: Tree models showed perfect scores due to leakage/trivial separability; LogReg with calibrated probabilities and tuned threshold yields robust and defensible performance with controllable precision/recall trade-offs.
- How: Dropped leakage-prone features by default in training; ran PR-curve threshold search; saved artifacts under `results/models/`; updated `03_infer.py` to consume `best_threshold.json`.
- Outcome: A reproducible, deployable pipeline with realistic performance metrics, consistent scoring, and clear operational output (`at_risk`).

Next updates will be appended as phases complete (deployment/inference, reporting, Kaggle notebook version).
