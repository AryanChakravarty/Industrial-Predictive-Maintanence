# Cost / Benefit Analysis

This document summarizes how we chose the operating threshold for the primary model (Logistic Regression) using cost-sensitive analysis.

- Cost assumptions:
  - Cost of a missed failure (False Negative): 10 units
  - Cost of a false alarm (False Positive): 1 unit
  - These are configurable parameters in `02_preprocess_and_train.py`.

- Method:
  - Compute expected total cost over thresholds t ∈ [0.05, 0.99].
  - For each t, count FP and FN on the test set; total cost = 10*FN + 1*FP.
  - Choose t that minimizes total cost.

- Outputs:
  - Cost curve plot: `results/visualizations/logreg_cost_vs_threshold.png`
  - Selected threshold and metrics: `results/metrics/primary_threshold_metrics.json`

- Current operating point (from metrics JSON):
  - Precision ~0.65, Recall ~0.79, F1 ~0.71
  - Rationale: favors catching true failures while balancing false alarms, minimizing expected cost under the assumed cost ratio.

- Notes:
  - If your maintenance cost model is different, adjust cost weights and re-run training to derive a new threshold and confusion matrix.



