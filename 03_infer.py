import argparse
import pandas as pd
import joblib
from pathlib import Path
import json


def main():
	parser = argparse.ArgumentParser(description="Inference script for Predictive Maintenance classifier")
	parser.add_argument("--model", required=True, help="Path to trained .joblib model")
	parser.add_argument("--input_csv", required=True, help="Path to input CSV with same schema as training data (excluding target)")
	parser.add_argument("--output_csv", required=True, help="Path to save predictions CSV")
	args = parser.parse_args()

	model_path = Path(args.model)
	in_path = Path(args.input_csv)
	out_path = Path(args.output_csv)

	print("[INFO] Loading model:", model_path)
	pipe = joblib.load(model_path)

	# Load thresholds
	global_threshold = None
	per_type_thresholds = None
	th_path = model_path.parent / "best_threshold.json"
	per_type_path = model_path.parent / "per_machine_type_thresholds.json"
	if th_path.exists():
		try:
			with open(th_path, "r") as f:
				global_threshold = float(json.load(f).get("threshold", None))
			print(f"[INFO] Loaded global threshold: {global_threshold} from {th_path}")
		except Exception:
			global_threshold = None
	if per_type_path.exists():
		try:
			with open(per_type_path, "r") as f:
				per_type_thresholds = json.load(f)
			print(f"[INFO] Loaded per-machine-type thresholds from {per_type_path}")
		except Exception:
			per_type_thresholds = None

	print("[INFO] Reading:", in_path)
	df = pd.read_csv(in_path, low_memory=False)

	# Predict
	print("[INFO] Running inference...")
	pred = pipe.predict(df)
	proba = None
	if hasattr(pipe, "predict_proba"):
		try:
			proba = pipe.predict_proba(df)[:, 1]
		except Exception:
			proba = None
	elif hasattr(pipe, "decision_function"):
		try:
			proba = pipe.decision_function(df)
		except Exception:
			proba = None

	out_df = df.copy()
	out_df["prediction"] = pred
	if proba is not None:
		out_df["score"] = proba

		# Apply thresholds
		if per_type_thresholds is not None and "Machine_Type" in out_df.columns:
			def apply_per_type(row):
				th = per_type_thresholds.get(str(row.get("Machine_Type")), global_threshold)
				if th is None:
					return 1 if row["score"] >= 0.5 else 0
				return 1 if row["score"] >= float(th) else 0
			out_df["at_risk"] = out_df.apply(apply_per_type, axis=1)
		elif global_threshold is not None:
			out_df["at_risk"] = (out_df["score"] >= global_threshold).astype(int)

	out_df.to_csv(out_path, index=False)
	print("[INFO] Saved predictions =>", out_path)


if __name__ == "__main__":
	main()
