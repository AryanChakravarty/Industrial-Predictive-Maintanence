import sys
from pathlib import Path
import pandas as pd
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

RAW_PATH = Path("data/raw/factory_sensor_simulator_2040.csv")
OUT_JSON = Path("results/metrics/fault_type_classifier_report.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

# Candidate label names
LABEL_CANDIDATES = ["Failure_Type", "Fault_Type", "FailureCategory"]


def main():
	df = pd.read_csv(RAW_PATH, low_memory=False)
	label_col = next((c for c in LABEL_CANDIDATES if c in df.columns), None)
	if label_col is None:
		print("[INFO] No fault-type label column found (tried:", LABEL_CANDIDATES, ") — skipping.")
		OUT_JSON.write_text(json.dumps({"status": "skipped", "reason": "no_fault_type_column"}, indent=2))
		return

	print("[INFO] Training fault-type classifier on:", label_col)
	df = df.dropna(subset=[label_col])
	y = df[label_col].astype(str)
	X = df.drop(columns=[label_col])

	numeric_cols = X.select_dtypes(include=["number", "float64", "int64"]).columns.tolist()
	categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

	preprocessor = ColumnTransformer(
		transformers=[
			("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler(with_mean=False))]), numeric_cols),
			("cat", Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=True))]), categorical_cols),
		],
		remainder="drop",
		sparse_threshold=1.0
	)

	model = Pipeline(steps=[
		("prep", preprocessor),
		("clf", LogisticRegression(max_iter=300, n_jobs=-1))
	])

	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
	model.fit(X_train, y_train)
	y_pred = model.predict(X_test)
	rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
	OUT_JSON.write_text(json.dumps(rep, indent=2))
	print("[INFO] Fault-type classifier report saved =>", OUT_JSON)


if __name__ == "__main__":
	main()
