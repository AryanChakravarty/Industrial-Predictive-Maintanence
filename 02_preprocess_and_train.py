import os
import json
import time
import joblib
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
	accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
	classification_report, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: SHAP for explanations
import shap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import precision_recall_curve, average_precision_score

# Cost parameters (can be adjusted)
COST_FALSE_NEGATIVE = 10.0  # missed failure cost unit
COST_FALSE_POSITIVE = 1.0   # unnecessary maintenance cost unit

# Define suspicious (leak) features to drop by default
SUSPICIOUS = [
	"Remaining_Useful_Life_days",
	"Error_Codes_Last_30_Days",
	"Last_Maintenance_Days_Ago",
	"AI_Override_Events"
]

# -------------------------------
# Paths and setup
# -------------------------------
RAW_PATH = Path("data/raw/factory_sensor_simulator_2040.csv")
PROC_DIR = Path("data/processed")
RESULTS_MODELS = Path("results/models")
RESULTS_METRICS = Path("results/metrics")
RESULTS_VIZ = Path("results/visualizations")

for p in [PROC_DIR, RESULTS_MODELS, RESULTS_METRICS, RESULTS_VIZ]:
	p.mkdir(parents=True, exist_ok=True)

TARGET = "Failure_Within_7_Days"
RANDOM_STATE = 42
TRAIN_SIZE = 0.8
# To keep training fast on 500k rows, sample (set to None for full data)
MAX_ROWS = 200_000

print("[INFO] Loading data from:", RAW_PATH)
df = pd.read_csv(RAW_PATH, low_memory=False)
print(f"[INFO] Raw rows: {len(df):,}")

# Drop suspicious features by default (no-leak training)
drop_now = [c for c in SUSPICIOUS if c in df.columns]
if drop_now:
	print("[INFO] Dropping suspicious/no-leak features by default:", drop_now)
	df = df.drop(columns=drop_now)

if MAX_ROWS is not None and len(df) > MAX_ROWS:
	# Preserve class distribution when sampling
	df_pos = df[df[TARGET] == True]
	df_neg = df[df[TARGET] == False]
	pos_keep = int(MAX_ROWS * df_pos.shape[0] / len(df))
	neg_keep = MAX_ROWS - pos_keep
	df = pd.concat([
		df_pos.sample(n=min(pos_keep, len(df_pos)), random_state=RANDOM_STATE),
		df_neg.sample(n=min(neg_keep, len(df_neg)), random_state=RANDOM_STATE)
	], axis=0).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
	print(f"[INFO] Downsampled to {len(df):,} rows (class-preserving)")

# Basic cleaning / types
if df["AI_Supervision"].dtype == "object":
	df["AI_Supervision"] = (
		df["AI_Supervision"].astype(str).str.lower().map({"true": True, "false": False})
	)
	df["AI_Supervision"] = df["AI_Supervision"].fillna(False)

# Drop obvious ID columns that leak nothing
id_cols = ["Machine_ID"]
df = df.drop(columns=[c for c in id_cols if c in df.columns], errors="ignore")

# Split features/target
y = df[TARGET].astype(bool)
X = df.drop(columns=[TARGET])

# Identify columns
numeric_cols = X.select_dtypes(include=["number", "float64", "int64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
print("[INFO] Numeric cols:", len(numeric_cols), "| Categorical cols:", len(categorical_cols))

# Train/test split (time-based if Installation_Year present)
if "Installation_Year" in df.columns:
	print("[INFO] Using time-based split by Installation_Year...")
	df_sorted = df.sort_values("Installation_Year").reset_index(drop=True)
	y = df_sorted[TARGET].astype(bool)
	X = df_sorted.drop(columns=[TARGET])
	cut = int(len(df_sorted) * TRAIN_SIZE)
	X_train, X_test = X.iloc[:cut], X.iloc[cut:]
	y_train, y_test = y.iloc[:cut], y.iloc[cut:]
else:
	print("[INFO] Using stratified random split ( Installation_Year not found )...")
	y = df[TARGET].astype(bool)
	X = df.drop(columns=[TARGET])
	X_train, X_test, y_train, y_test = train_test_split(
		X, y, train_size=TRAIN_SIZE, stratify=y, random_state=RANDOM_STATE
	)
print(f"[INFO] Train: {len(X_train):,} | Test: {len(X_test):,}")

# Preprocessor pipelines
numeric_transformer = Pipeline(steps=[
	("imputer", SimpleImputer(strategy="median")),
	("scaler", StandardScaler(with_mean=False))  # sparse friendly
])

categorical_transformer = Pipeline(steps=[
	("imputer", SimpleImputer(strategy="most_frequent")),
	("ohe", OneHotEncoder(handle_unknown="ignore", sparse=True))
])

preprocessor = ColumnTransformer(
	transformers=[
		("num", numeric_transformer, numeric_cols),
		("cat", categorical_transformer, categorical_cols),
	],
	remainder="drop",
	sparse_threshold=1.0
)

# Models to train (LogReg is primary)
models = {
	"log_reg": LogisticRegression(
		max_iter=300,
		n_jobs=-1,
		class_weight="balanced",
		random_state=RANDOM_STATE
	),
	"decision_tree": DecisionTreeClassifier(
		max_depth=12,
		min_samples_split=50,
		min_samples_leaf=20,
		class_weight="balanced",
		random_state=RANDOM_STATE
	),
	"random_forest": RandomForestClassifier(
		n_estimators=200,
		max_depth=18,
		min_samples_split=50,
		min_samples_leaf=20,
		n_jobs=-1,
		class_weight="balanced_subsample",
		random_state=RANDOM_STATE
	),
	"linear_svc": LinearSVC(
		C=1.0,
		class_weight="balanced",
		random_state=RANDOM_STATE
	)
}


def evaluate(name, y_true, y_pred, y_scores=None):
	metrics = {
		"accuracy": accuracy_score(y_true, y_pred),
		"precision": precision_score(y_true, y_pred, zero_division=0),
		"recall": recall_score(y_true, y_pred, zero_division=0),
		"f1": f1_score(y_true, y_pred, zero_division=0),
	}
	if y_scores is not None:
		try:
			metrics["roc_auc"] = roc_auc_score(y_true, y_scores)
		except Exception:
			metrics["roc_auc"] = None
	print(f"\n[RESULTS] {name}")
	print(json.dumps(metrics, indent=2))
	print("\n" + classification_report(y_true, y_pred, zero_division=0))
	return metrics


def save_confusion_matrix(y_true, y_pred, title, out_path):
	cm = confusion_matrix(y_true, y_pred)
	plt.figure(figsize=(5,4))
	sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
	plt.title(title)
	plt.xlabel('Predicted')
	plt.ylabel('Actual')
	plt.tight_layout()
	plt.savefig(out_path, dpi=200)
	plt.close()


def save_roc_pr_curves(name, model, X_test, y_test, out_prefix):
	# Try to get continuous scores
	y_scores = None
	if hasattr(model, "predict_proba"):
		try:
			y_scores = model.predict_proba(X_test)[:, 1]
		except Exception:
			y_scores = None
	elif hasattr(model, "decision_function"):
		try:
			y_scores = model.decision_function(X_test)
		except Exception:
			y_scores = None

	if y_scores is None:
		return None

	plt.figure()
	RocCurveDisplay.from_predictions(y_test, y_scores)
	plt.title(f"ROC Curve - {name}")
	plt.tight_layout()
	plt.savefig(f"{out_prefix}_roc.png", dpi=200)
	plt.close()

	plt.figure()
	PrecisionRecallDisplay.from_predictions(y_test, y_scores)
	plt.title(f"Precision-Recall Curve - {name}")
	plt.tight_layout()
	plt.savefig(f"{out_prefix}_pr.png", dpi=200)
	plt.close()

	return y_scores


all_metrics = {}

for name, clf in models.items():
	print(f"\n[INFO] Training: {name}")
	pipe = Pipeline(steps=[
		("prep", preprocessor),
		("clf", clf)
	])
	t0 = time.time()
	pipe.fit(X_train, y_train)
	train_time = time.time() - t0

	# Predictions
	y_pred = pipe.predict(X_test)

	# Scores for ROC/PR
	y_scores = None
	if hasattr(clf, "predict_proba"):
		try:
			y_scores = pipe.predict_proba(X_test)[:, 1]
		except Exception:
			pass
	elif hasattr(clf, "decision_function"):
		try:
			y_scores = pipe.decision_function(X_test)
		except Exception:
			pass

	metrics = evaluate(name, y_test, y_pred, y_scores)
	metrics["train_time_sec"] = round(train_time, 2)
	all_metrics[name] = metrics

	# Save model
	model_path = RESULTS_MODELS / f"{name}.joblib"
	joblib.dump(pipe, model_path)
	print(f"[INFO] Saved model => {model_path}")

	# Save confusion matrix
	cm_path = RESULTS_VIZ / f"cm_{name}.png"
	save_confusion_matrix(y_test, y_pred, f"Confusion Matrix - {name}", cm_path)
	print(f"[INFO] Saved confusion matrix => {cm_path}")

	# Save ROC/PR curves if possible
	_ = save_roc_pr_curves(name, pipe, X_test, y_test, str(RESULTS_VIZ / f"{name}"))

# Save metrics JSON
with open(RESULTS_METRICS / "classification_metrics.json", "w") as f:
	json.dump(all_metrics, f, indent=2)
print("\n[INFO] Metrics saved =>", RESULTS_METRICS / "classification_metrics.json")

# ---------------------------------------------
# Cost-sensitive threshold selection for primary (LogReg)
# ---------------------------------------------
def compute_costs(y_true, scores, thresholds, c_fn=COST_FALSE_NEGATIVE, c_fp=COST_FALSE_POSITIVE):
	costs = []
	for t in thresholds:
		yhat = (scores >= t).astype(int)
		fp = np.sum((yhat == 1) & (y_true == 0))
		fn = np.sum((yhat == 0) & (y_true == 1))
		costs.append(c_fn * fn + c_fp * fp)
	return np.array(costs)

best_model_path = RESULTS_MODELS / "best_model.joblib"
best_threshold_path = RESULTS_MODELS / "best_threshold.json"
primary_name = "log_reg"
primary_threshold = 0.5

if (RESULTS_MODELS / f"{primary_name}.joblib").exists():
	print("\n[INFO] Threshold tuning for primary model (Logistic Regression)...")
	log_pipe = joblib.load(RESULTS_MODELS / f"{primary_name}.joblib")
	try:
		proba = log_pipe.predict_proba(X_test)[:, 1]
		prec, rec, th = precision_recall_curve(y_test, proba)
		f1_scores = (2 * prec * rec) / (prec + rec + 1e-12)
		best_idx = int(np.nanargmax(f1_scores))
		primary_threshold = float(th[max(best_idx - 1, 0)])
		print(f"[INFO] Primary tuned threshold by F1: {primary_threshold:.4f} (F1={f1_scores[best_idx]:.4f})")

		# Cost-sensitive selection
		grid = np.linspace(0.05, 0.99, 60)
		costs = compute_costs(y_test.values.astype(int), proba, grid)
		best_cost_idx = int(np.argmin(costs))
		best_cost_th = float(grid[best_cost_idx])
		print(f"[INFO] Best cost threshold: {best_cost_th:.4f} (Cost={costs[best_cost_idx]:.0f}, cFN={COST_FALSE_NEGATIVE}, cFP={COST_FALSE_POSITIVE})")

		# Plot cost curve
		plt.figure(figsize=(7,4))
		plt.plot(grid, costs, label="Expected Cost")
		plt.axvline(best_cost_th, color='r', linestyle='--', label=f"Best Cost th={best_cost_th:.2f}")
		plt.xlabel("Threshold")
		plt.ylabel("Expected Cost (units)")
		plt.title("Cost vs Threshold (LogReg)")
		plt.legend()
		plt.tight_layout()
		plt.savefig(RESULTS_VIZ / "logreg_cost_vs_threshold.png", dpi=200)
		plt.close()

		# Select operating threshold: prefer cost-minimizing threshold
		primary_threshold = best_cost_th

		# Evaluate at chosen threshold
		y_pred_tuned = (proba >= primary_threshold).astype(int)
		tuned_metrics = {
			"accuracy": accuracy_score(y_test, y_pred_tuned),
			"precision": precision_score(y_test, y_pred_tuned, zero_division=0),
			"recall": recall_score(y_test, y_pred_tuned, zero_division=0),
			"f1": f1_score(y_test, y_pred_tuned, zero_division=0),
			"average_precision": average_precision_score(y_test, proba),
			"threshold": primary_threshold,
			"cost_fn": COST_FALSE_NEGATIVE,
			"cost_fp": COST_FALSE_POSITIVE
		}
		print("[RESULTS] PRIMARY (LogReg) @ cost-optimal threshold:", json.dumps(tuned_metrics, indent=2))
		with open(RESULTS_METRICS / "primary_threshold_metrics.json", "w") as f:
			json.dump(tuned_metrics, f, indent=2)

		# Persist primary model and threshold
		joblib.dump(log_pipe, best_model_path)
		with open(best_threshold_path, "w") as f:
			json.dump({"threshold": primary_threshold, "c_fn": COST_FALSE_NEGATIVE, "c_fp": COST_FALSE_POSITIVE}, f, indent=2)
		print("[INFO] Saved PRIMARY model =>", best_model_path)
		print("[INFO] Saved PRIMARY threshold =>", best_threshold_path)
		save_confusion_matrix(y_test, y_pred_tuned, "Confusion Matrix - log_reg (cost-optimal)", RESULTS_VIZ / "cm_log_reg_cost_optimal.png")
	except Exception as e:
		print("[WARN] Primary threshold tuning skipped:", e)
else:
	print("[WARN] Primary model not found; skipping threshold tuning/persist.")

# ---------------------------------------------
# Per-machine-type thresholds (if Machine_Type available)
# ---------------------------------------------
per_type_thresholds = {}
if "Machine_Type" in X_test.columns and (RESULTS_MODELS / f"{primary_name}.joblib").exists():
	print("\n[INFO] Computing per-machine-type thresholds (cost-optimal)...")
	log_pipe = joblib.load(RESULTS_MODELS / f"{primary_name}.joblib")
	proba_all = log_pipe.predict_proba(X_test)[:, 1]
	X_test_mt = X_test.copy()
	X_test_mt["__score__"] = proba_all
	X_test_mt["__y__"] = y_test.values.astype(int)
	for mtype, g in X_test_mt.groupby("Machine_Type"):
		if len(g) < 200:
			continue
		grid = np.linspace(0.05, 0.99, 60)
		costs = compute_costs(g["__y__"].values, g["__score__"].values, grid)
		best_idx = int(np.argmin(costs))
		per_type_thresholds[mtype] = float(grid[best_idx])
	with open(RESULTS_MODELS / "per_machine_type_thresholds.json", "w") as f:
		json.dump(per_type_thresholds, f, indent=2)
	print("[INFO] Saved per-machine-type thresholds =>", RESULTS_MODELS / "per_machine_type_thresholds.json")

# ---------------------------------------------
# Stratified 5-fold cross-validation on RandomForest
# ---------------------------------------------
print("\n[INFO] 5-fold CV for RandomForest (F1 / ROC-AUC / PR-AUC)...")
rf_pipe = joblib.load(RESULTS_MODELS / "random_forest.joblib")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
try:
	X_all = pd.concat([X_train, X_test], axis=0)
	y_all = pd.concat([y_train, y_test], axis=0)
	scores_f1 = cross_val_score(rf_pipe, X_all, y_all, cv=skf, scoring="f1")
	scores_roc = cross_val_score(rf_pipe, X_all, y_all, cv=skf, scoring="roc_auc")
	scores_pr = cross_val_score(rf_pipe, X_all, y_all, cv=skf, scoring="average_precision")
	cv_report = {
		"f1_mean": float(scores_f1.mean()), "f1_std": float(scores_f1.std()),
		"roc_auc_mean": float(scores_roc.mean()), "roc_auc_std": float(scores_roc.std()),
		"pr_auc_mean": float(scores_pr.mean()), "pr_auc_std": float(scores_pr.std())
	}
	print("[RESULTS] RF 5-fold CV:", json.dumps(cv_report, indent=2))
	with open(RESULTS_METRICS / "rf_cv_report.json", "w") as f:
		json.dump(cv_report, f, indent=2)
except Exception as e:
	print("[WARN] RF CV skipped:", e)

# ---------------------------------------------
# Leakage audit: retrain RF without suspicious features
# ---------------------------------------------
print("\n[INFO] Leakage audit (drop suspicious features) ...")
suspicious = [
	"Remaining_Useful_Life_days",  # often future information
	"Error_Codes_Last_30_Days",
	"Last_Maintenance_Days_Ago",
	"AI_Override_Events"
]
X_leak = X.copy()
cols_to_drop = [c for c in suspicious if c in X_leak.columns]
if cols_to_drop:
	print("[INFO] Dropping:", cols_to_drop)
	X_leak = X_leak.drop(columns=cols_to_drop)
else:
	print("[INFO] No suspicious columns present to drop.")

X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
	X_leak, y, train_size=TRAIN_SIZE, stratify=y, random_state=RANDOM_STATE
)

preprocessor_leak = ColumnTransformer(
	transformers=[
		("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler(with_mean=False))]), X_train_l.select_dtypes(include=["number", "float64", "int64"]).columns.tolist()),
		("cat", Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=True))]), X_train_l.select_dtypes(include=["object", "category", "bool"]).columns.tolist()),
	],
	remainder="drop",
	sparse_threshold=1.0
)

rf_audit = Pipeline(steps=[("prep", preprocessor_leak), ("clf", RandomForestClassifier(
	n_estimators=200, max_depth=18, min_samples_split=50, min_samples_leaf=20, n_jobs=-1, class_weight="balanced_subsample", random_state=RANDOM_STATE
))])

rf_audit.fit(X_train_l, y_train_l)
y_pred_audit = rf_audit.predict(X_test_l)
try:
	y_proba_audit = rf_audit.predict_proba(X_test_l)[:, 1]
except Exception:
	y_proba_audit = None
leak_metrics = evaluate("random_forest_no_leak_feats", y_test_l, y_pred_audit, y_proba_audit)
with open(RESULTS_METRICS / "leakage_audit_metrics.json", "w") as f:
	json.dump(leak_metrics, f, indent=2)
print("[INFO] Leakage audit metrics saved =>", RESULTS_METRICS / "leakage_audit_metrics.json")

# ---------------------------------------------
# Feature importance (RandomForest) + SHAP (with dependence fix)
# ---------------------------------------------
if "random_forest" in models:
	print("\n[INFO] Generating feature importance and SHAP for RandomForest...")
	# Reload trained RF pipeline
	rf_pipe = joblib.load(RESULTS_MODELS / "random_forest.joblib")
	# Extract trained RF and preprocessor
	trained_rf = rf_pipe.named_steps["clf"]
	prep = rf_pipe.named_steps["prep"]

	# Build feature names after preprocessing
	feature_names = []
	# Numeric names
	feature_names.extend(numeric_cols)
	# Categorical names from OHE
	try:
		ohe = prep.named_transformers_["cat"].named_steps["ohe"]
		ohe_names = ohe.get_feature_names_out(categorical_cols).tolist()
		feature_names = numeric_cols + ohe_names
	except Exception:
		feature_names = [f"f_{i}" for i in range(prep.transform(X_train[:1]).shape[1])]

	# Transform a manageable sample
	sample_n = min(5000, len(X_train))
	X_train_sample = X_train.sample(n=sample_n, random_state=RANDOM_STATE)
	X_trans = prep.transform(X_train_sample)
	try:
		X_dense = X_trans.toarray()
	except Exception:
		X_dense = np.asarray(X_trans)

	# Feature importance (Gini)
	try:
		importances = trained_rf.feature_importances_
		fi_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False).head(30)
		plt.figure(figsize=(8,10))
		plt.barh(fi_df["feature"][::-1], fi_df["importance"][::-1])
		plt.title("RandomForest Feature Importance (Top 30)")
		plt.tight_layout()
		plt.savefig(RESULTS_VIZ / "rf_feature_importance_top30.png", dpi=200)
		plt.close()
		print("[INFO] Saved =>", RESULTS_VIZ / "rf_feature_importance_top30.png")
	except Exception as e:
		print("[WARN] Could not compute RF feature importances:", e)

	# SHAP explanations
	try:
		shap_explainer = shap.TreeExplainer(trained_rf)
		shap_values = shap_explainer.shap_values(X_dense)
		# For binary classification shap returns list [neg, pos]
		if isinstance(shap_values, list) and len(shap_values) > 1:
			shap_vals_for_plots = shap_values[1]
		else:
			shap_vals_for_plots = shap_values

		# Summary bar
		plt.figure()
		shap.summary_plot(shap_vals_for_plots, X_dense, feature_names=feature_names, plot_type="bar", show=False, max_display=30)
		plt.tight_layout()
		plt.savefig(RESULTS_VIZ / "shap_summary_bar_top30.png", dpi=200)
		plt.close()
		print("[INFO] Saved =>", RESULTS_VIZ / "shap_summary_bar_top30.png")

		# Beeswarm
		plt.figure()
		shap.summary_plot(shap_vals_for_plots, X_dense, feature_names=feature_names, show=False, max_display=30)
		plt.tight_layout()
		plt.savefig(RESULTS_VIZ / "shap_beeswarm_top30.png", dpi=200)
		plt.close()
		print("[INFO] Saved =>", RESULTS_VIZ / "shap_beeswarm_top30.png")

		# Dependence plots for top 3 features
		try:
			if 'fi_df' in locals() and len(fi_df) > 0:
				for feat in fi_df.head(3)["feature"].tolist():
					plt.figure()
					shap.dependence_plot(feat, shap_vals_for_plots, X_dense, feature_names=feature_names, show=False)
					plt.tight_layout()
					fname = f"shap_dependence_{feat.replace(':','_').replace(' ','_')}.png"
					plt.savefig(RESULTS_VIZ / fname, dpi=200)
					plt.close()
					print("[INFO] Saved =>", RESULTS_VIZ / fname)
		except Exception as e:
			print("[WARN] Could not create SHAP dependence plots:", e)

	except Exception as e:
		print("[WARN] SHAP explanation failed:", e)

print("\n[INFO] Topline comparison:")
for k, v in all_metrics.items():
	compact = {}
	for m in v:
		compact[m] = round(v[m], 4) if isinstance(v[m], float) else v[m]
	print(k, "=>", compact)

print("\n[INFO] Done. Artifacts saved under 'results/' and processed data under 'data/processed' (if used).")
print("[NEXT] Use best_model.joblib with 03_infer.py; it will auto-apply the saved threshold.")
print("[NEXT] Per-type thresholds available (if saved) for advanced inference.")

# ---------------------------------------------
# Per-Machine-Type performance breakdown for best model (RandomForest)
# ---------------------------------------------
try:
	print("[INFO] Per-machine-type performance (RandomForest)...")
	rf_pipe = joblib.load(RESULTS_MODELS / "random_forest.joblib")
	# Precompute predictions once to avoid repeated heavy calls
	y_pred_all = rf_pipe.predict(X_test)
	y_pred_all_s = pd.Series(y_pred_all, index=X_test.index)
	# Align test subset with original df indices
	X_test_with_type = X_test.copy()
	if "Machine_Type" in df.columns:
		X_test_with_type["Machine_Type"] = df.loc[X_test.index, "Machine_Type"].values
		group_report = {}
		for mtype, sub_idx in X_test_with_type.groupby("Machine_Type").groups.items():
			y_true_g = y_test.loc[sub_idx]
			y_pred_g = y_pred_all_s.loc[sub_idx].values
			group_report[mtype] = {
				"support": int(len(y_true_g)),
				"precision": float(precision_score(y_true_g, y_pred_g, zero_division=0)),
				"recall": float(recall_score(y_true_g, y_pred_g, zero_division=0)),
				"f1": float(f1_score(y_true_g, y_pred_g, zero_division=0))
			}
		with open(RESULTS_METRICS / "per_machine_type_report.json", "w") as f:
			json.dump(group_report, f, indent=2)
		print("[INFO] Saved per-machine-type report =>", RESULTS_METRICS / "per_machine_type_report.json")
	else:
		print("[INFO] Machine_Type not found; skipping per-type breakdown.")
except Exception as e:
	print("[WARN] Per-type breakdown skipped:", e)