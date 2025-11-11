# Final Project Report: Predictive Maintenance for Industrial IoT

0. Abstract
This project designs and evaluates a software-based predictive maintenance (PdM) system that forecasts equipment failures within a 7‑day horizon using industrial sensor and operational data. We implement a defensible end‑to‑end pipeline: no‑leak feature selection, time‑based splitting to mimic deployment, class imbalance handling, cost‑sensitive thresholding, per‑machine‑type thresholds, cross‑validation, and model explainability via SHAP. The primary model (Logistic Regression) achieves precision≈0.655, recall≈0.785, F1≈0.714 at a cost‑optimized threshold on a large synthetic dataset (500k rows). We provide comprehensive artifacts (metrics, plots, inference CLI) and discuss limitations and future enhancements.

0.5. Background: Key Concepts and Terminology
To ensure clarity for readers unfamiliar with machine learning terminology, this section explains fundamental concepts and evaluation methods used throughout this report.

Machine Learning Fundamentals:
- Features: Input variables (e.g., temperature, vibration, operational hours) that the model uses to make predictions.
- Labels/Targets: The outcome we want to predict (here, Failure_Within_7_Days: True/False).
- Training: The process of learning patterns from historical data to build a predictive model.
- Testing/Validation: Evaluating model performance on unseen data to estimate how well it will perform in practice.
- Classification: A type of ML problem where the goal is to assign input data to predefined categories (here, "will fail" vs "will not fail").

Data Handling Concepts:
- Data Leakage: When information from the future or target variable accidentally enters the training data, leading to unrealistically high performance. We prevent this by excluding features that contain future information.
- Class Imbalance: A situation where one class (e.g., "no failure") significantly outnumbers the other (e.g., "failure"), which can skew model performance. We address this using class weights.
- Train/Test Split: Dividing data into training (used to learn) and testing (used to evaluate) sets. We use a time-based split to mimic real deployment scenarios.
- Preprocessing: Cleaning and transforming raw data (handling missing values, scaling, encoding categorical variables) before model training.

Evaluation Metrics:
- Accuracy: The proportion of correct predictions overall. Can be misleading when classes are imbalanced.
- Precision: Of all instances predicted as "failure," how many were actually failures? High precision means few false alarms.
- Recall (Sensitivity): Of all actual failures, how many did we catch? High recall means we miss few real failures.
- F1-Score: A balanced metric combining precision and recall (harmonic mean). Useful when both are important.
- ROC-AUC: Area under the Receiver Operating Characteristic curve; measures how well the model distinguishes between classes across all thresholds (range 0-1, higher is better).
- PR AUC (Average Precision): Area under the Precision-Recall curve; more informative than ROC-AUC when classes are imbalanced.
- Confusion Matrix: A table showing True Positives, False Positives, False Negatives, and True Negatives, helping diagnose error types.

Advanced Concepts:
- Cost-Sensitive Learning: Optimizing model decisions based on the real-world cost of different error types (e.g., missing a failure costs more than a false alarm).
- Threshold Tuning: Adjusting the decision boundary for binary classification. Instead of default 0.5, we find the threshold that minimizes business cost.
- Cross-Validation: Repeatedly splitting data into train/test sets to get more robust performance estimates and reduce overfitting risk.
- Explainability: Understanding which features drive model predictions. We use SHAP (SHapley Additive exPlanations) to provide interpretable insights.
- Feature Importance: A ranking of how much each feature contributes to model predictions, helping identify key failure indicators.

These concepts form the foundation for understanding our methodology, results, and conclusions presented in subsequent sections.

1. Introduction
- Brief overview: Predictive Maintenance (PdM) applies machine learning to sensor/operational data to detect precursors of failure and trigger timely interventions.
- Context and relevance: In Industry 4.0/5.0 factories, continuous sensing (temperature, vibration, power) enables proactive maintenance. PdM reduces unplanned downtime, improves asset utilization, and enhances safety. Our project operationalizes a realistic, reproducible PdM workflow on a rich industrial dataset.

2. Motivation
- Why it matters: Downtime is costly; reactive repairs are late and preventive schedules can be inefficient. PdM promises fewer breakdowns, better planning, and optimized maintenance spend.
- Real‑world/academic significance: Practically, PdM lowers total cost of ownership and risk. Academically, it is a fertile area for robust ML that must avoid leakage, respect time, and align decisions with business cost.

3. Scope of the Project
- Boundaries: Software‑only, dataset‑driven failure prediction for 7‑day risk. No hardware integration, no live streaming, no on‑prem deployment.
- Included: Data exploration; no‑leak feature policy; time‑based validation; model comparison; cost‑sensitive thresholding; per‑type thresholds; explainability (SHAP); data‑quality checks; inference CLI; concise reporting.
- Excluded: Sensor deployment; economic ROI modeling; full MLOps stack (model registry, CI/CD) and real‑time APIs (marked as future work).

4. Literature Review
- Summary of existing work: Reviews highlight IoT‑enabled PdM’s benefits (reliability, cost savings) and challenges (data volume/quality, integration). Comparative studies evaluate ML algorithms; frameworks stress feature coherence and process integration.
- Key references and findings: Kim et al. (smart factory PdM); Tariq & Khan (IoT PdM benefits/complexities); Patil et al. (RF/DT strong for failure types); Florian et al. (methodology, features, data maturity); Pascal & Erdős (AI‑driven frameworks). These inform our leakage control, feature curation, and cost‑aware decisioning.

5. Research Gap
- What’s lacking: Many demonstrations overestimate performance due to leakage or random splits, ignore cost‑sensitive decisions, and present limited per‑asset analysis.
- Our value: We enforce no‑leak features, validate with a time split, select thresholds by explicit costs, compute optional per‑machine‑type thresholds, and provide complete artifacts for reproducibility.

6. Novelty / Innovation
- Unique aspects: No‑leak policy; time‑aware split; cost curve to pick operating thresholds; per‑type thresholds; SHAP‑based insights.
- Creative methods: Cost function (10×FN : 1×FP) to reflect maintenance priorities; per‑type threshold mapping for operational tailoring; consolidated reports and CLI for ready adoption.

7. Problem Statement
- Clear definition: Predict whether a machine will fail within 7 days using historical sensor/operational data, producing actionable alerts.
- Specific objectives: (i) Build a robust classifier; (ii) avoid leakage; (iii) validate with time‑based split; (iv) optimize threshold by cost; (v) explain predictions; (vi) provide inference tooling.

8. System Design & Architecture
- Architecture diagram (include): `results/visualizations/architecture.png`.
- Components and data flow:
  - Ingest: `data/raw/factory_sensor_simulator_2040.csv` → EDA → data quality checks.
  - Preprocess: impute (median/mode), scale numerics, one‑hot encode categoricals via ColumnTransformer.
  - Train/Evaluate: LogReg (primary) + baselines (DT, RF, LinearSVC); time‑based split; CM, ROC/PR; CV; SHAP.
  - Thresholding: Global threshold by cost; optional per‑type thresholds.
  - Inference: `03_infer.py` outputs `prediction`, `score`, `at_risk` (applies global/per‑type thresholds).

9. Description of the Environment
- Tools/platforms/frameworks: Python 3.8; pandas, numpy, scikit‑learn, matplotlib, seaborn, shap; local execution via `.py` scripts.
- Technical setup/simulation: Large synthetic dataset emulating industrial sensors across many machine types; time proxy via `Installation_Year` to mimic deployment.

10. Metrics Used
- Evaluation criteria: Accuracy, Precision, Recall, F1, ROC‑AUC, Average Precision (PR AUC), plus expected cost = 10×FN + 1×FP.
- Justification: Classification metrics for interpretability; PR AUC for class imbalance; cost metric aligns operating threshold with business impact (missed failure vs false alarm).

11. Performance Evaluation
- Results and analysis (primary model, cost‑optimal threshold ≈0.904): Accuracy ≈ 0.962, Precision ≈ 0.655, Recall ≈ 0.785, F1 ≈ 0.714, AP ≈ 0.746, demonstrating a balanced, cost‑aware trade‑off. See CM: `results/visualizations/cm_log_reg_cost_optimal.png`, cost curve: `logreg_cost_vs_threshold.png`.
- Comparisons: Baselines (DT/RF) deliver very high recall but lower precision (F1 ~0.61); LinearSVC is a strong classical baseline (F1 ~0.65–0.70). CV for RF: `results/metrics/rf_cv_report.json` confirms robustness.
- Prior work relation: Our methodology aligns with reviewed guidance (feature hygiene, process integration) and adds explicit cost‑based operating point selection often omitted in prior demos.

12. Conclusion
- Summary of findings: A no‑leak, time‑aware, cost‑optimized PdM classifier with clear artifacts achieves solid recall with reasonable precision; explainability and quality checks increase trust and operational readiness.
- Key takeaways: Avoid leakage for honest metrics; choose thresholds by business cost; document everything (metrics, plots, models) for decision‑makers and auditors.

17. Future Work
- Possible extensions: Time‑window features and trends; gradient boosting with calibration; drift monitoring/reporting; REST/Docker deployment; monthly retraining with operator feedback; RUL regression; multi‑class fault typing if labels emerge.
- Open questions: Best universal cost ratio across sites; site/type‑specific thresholds vs global; feature drift impact on threshold stability.

18. Reference
(Insert full citations for at least seven sources; use links provided in the review document.)

19. Code
- `01_data_exploration.py` — schema, distributions, missingness, quick correlations.
- `02_preprocess_and_train.py` — end‑to‑end: no‑leak training, time split, cost‑optimal threshold, CV, SHAP, per‑type metrics; saves models/plots/metrics.
- `03_infer.py` — batch inference with global/per‑type thresholds; outputs `prediction`, `score`, `at_risk`.
- `04_data_quality.py` — automated data quality checks; Markdown and JSON.
- `06_fault_type_classifier.py` — optional multi‑class classification if a fault label exists.

Appendix: Figures and paths to include
- Confusion Matrix (tuned): `results/visualizations/cm_log_reg_cost_optimal.png`
- Cost Curve: `results/visualizations/logreg_cost_vs_threshold.png`
- PR/ROC Curves: `results/visualizations/log_reg_pr.png`, `results/visualizations/log_reg_roc.png` (if generated)
- Feature Importance (RF): `results/visualizations/rf_feature_importance_top30.png`
- SHAP Summary/Beeswarm: `results/visualizations/shap_summary_bar_top30.png`, `results/visualizations/shap_beeswarm_top30.png`
- SHAP Dependence: `results/visualizations/shap_dependence_Operational_Hours.png`, `..._Vibration_mms.png`, `..._Temperature_C.png`
- Architecture Diagram (add): `results/visualizations/architecture.png`
- Per‑Type Metrics (table excerpt): `results/metrics/per_machine_type_report.json`
- Data Quality Summary: `results/data_quality.md`
