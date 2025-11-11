# Image Placement Guide for Final Report

## Section 8: System Design & Architecture
**Image to include:**
- `results/visualizations/architecture.png` 
- **Caption:** "System Architecture: Data flow from input through preprocessing, training, evaluation, threshold optimization, and inference"

---

## Section 10: Metrics Used
**Optional supporting figure:**
- You can mention that confusion matrices will be shown in Section 11, but no image is required here.

---

## Section 11: Performance Evaluation

### 11.1 Primary Model Results
**Images to include (in order):**

1. **Confusion Matrix (Primary Model - Cost-Optimal):**
   - `results/visualizations/cm_log_reg_cost_optimal.png`
   - **Caption:** "Confusion Matrix for Logistic Regression at Cost-Optimal Threshold (0.904)"
   - **Why:** Shows TP/FP/FN/TN for your primary model

2. **Cost Curve:**
   - `results/visualizations/logreg_cost_vs_threshold.png`
   - **Caption:** "Cost vs Threshold Curve: Selection of optimal threshold minimizing 10×FN + 1×FP"
   - **Why:** Justifies your threshold choice with business cost

3. **ROC Curve (Primary Model):**
   - `results/visualizations/log_reg_roc.png`
   - **Caption:** "ROC Curve for Logistic Regression"
   - **Why:** Shows threshold-independent ranking performance

4. **Precision-Recall Curve (Primary Model):**
   - `results/visualizations/log_reg_pr.png`
   - **Caption:** "Precision-Recall Curve for Logistic Regression"
   - **Why:** More informative than ROC for imbalanced classes

### 11.2 Baseline Comparisons
**Images to include (optional, for comparison):**

5. **Confusion Matrices for Baselines (grouped together):**
   - `results/visualizations/cm_random_forest.png` - Random Forest
   - `results/visualizations/cm_decision_tree.png` - Decision Tree
   - `results/visualizations/cm_linear_svc.png` - Linear SVC
   - **Caption:** "Confusion Matrices for Baseline Models: (a) Random Forest, (b) Decision Tree, (c) Linear SVC"
   - **Why:** Shows why LogReg was chosen as primary (better precision-recall balance)

6. **ROC Curves Comparison (optional):**
   - `results/visualizations/random_forest_roc.png`, `decision_tree_roc.png`, `linear_svc_roc.png`
   - **Caption:** "ROC Curves Comparison Across Models"

---

## Section 6: Novelty / Innovation (Explainability Section)
**Images to include:**

7. **Feature Importance:**
   - `results/visualizations/rf_feature_importance_top30.png`
   - **Caption:** "Random Forest Feature Importance (Top 30): Identifies key predictors of failure"
   - **Why:** Shows which features drive predictions

8. **SHAP Summary Bar:**
   - `results/visualizations/shap_summary_bar_top30.png`
   - **Caption:** "SHAP Feature Importance (Bar Plot): Average absolute impact on predictions"
   - **Why:** Quantifies feature contributions to model decisions

9. **SHAP Beeswarm Plot:**
   - `results/visualizations/shap_beeswarm_top30.png`
   - **Caption:** "SHAP Beeswarm Plot: Feature value distribution and impact on predictions"
   - **Why:** Shows how feature values influence predictions across the dataset

10. **SHAP Dependence Plots (Top 3 features):**
    - `results/visualizations/shap_dependence_Operational_Hours.png`
    - `results/visualizations/shap_dependence_Vibration_mms.png`
    - `results/visualizations/shap_dependence_Temperature_C.png`
    - **Caption:** "SHAP Dependence Plots for Key Features: (a) Operational Hours, (b) Vibration, (c) Temperature"
    - **Why:** Shows non-linear relationships and feature interactions

---

## Section 3: Scope of the Project (or Appendix)
**Supporting documents (optional):**

11. **Data Quality Report:**
    - `results/data_quality.md` (not an image, but a markdown file)
    - **Reference:** Mention in text that data quality checks were performed

---

## Summary Table

| Section | Image File | Purpose |
|---------|------------|---------|
| **8. System Design** | `architecture.png` | Show system components and data flow |
| **11. Performance** | `cm_log_reg_cost_optimal.png` | Primary model confusion matrix |
| **11. Performance** | `logreg_cost_vs_threshold.png` | **CRITICAL:** Justifies threshold choice |
| **11. Performance** | `log_reg_roc.png` | ROC curve for primary model |
| **11. Performance** | `log_reg_pr.png` | Precision-Recall curve |
| **11. Performance** | `cm_random_forest.png`, `cm_decision_tree.png`, `cm_linear_svc.png` | Baseline comparisons (optional) |
| **6. Innovation** | `rf_feature_importance_top30.png` | Feature importance ranking |
| **6. Innovation** | `shap_summary_bar_top30.png` | SHAP bar plot |
| **6. Innovation** | `shap_beeswarm_top30.png` | SHAP beeswarm plot |
| **6. Innovation** | `shap_dependence_*.png` (3 images) | SHAP dependence plots |

---

## Priority Order (Must Include vs Optional)

### **MUST INCLUDE (Core Results):**
1. `architecture.png` - Section 8
2. `cm_log_reg_cost_optimal.png` - Section 11
3. `logreg_cost_vs_threshold.png` - Section 11 ⭐ **MOST IMPORTANT**
4. `log_reg_pr.png` - Section 11
5. `rf_feature_importance_top30.png` - Section 6
6. `shap_summary_bar_top30.png` - Section 6

### **RECOMMENDED (Strong Support):**
7. `log_reg_roc.png` - Section 11
8. `shap_beeswarm_top30.png` - Section 6
9. At least 1-2 SHAP dependence plots - Section 6

### **OPTIONAL (Nice to Have):**
10. Baseline confusion matrices - Section 11
11. Other ROC/PR curves - Section 11

---

## Notes:
- **Cost curve (`logreg_cost_vs_threshold.png`)** is critical because it justifies your operating point—make sure it's prominent in Section 11
- **Architecture diagram** should appear in Section 8 when describing the system design
- **SHAP plots** belong in the explainability discussion (Section 6 or a subsection of Section 11)
- All images should have clear captions explaining what they show and why they matter

