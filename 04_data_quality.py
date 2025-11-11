import json
from pathlib import Path
import pandas as pd
import numpy as np

RAW_PATH = Path("data/raw/factory_sensor_simulator_2040.csv")
REPORT_JSON = Path("results/metrics/data_quality_report.json")
REPORT_MD = Path("results/data_quality.md")

REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
REPORT_MD.parent.mkdir(parents=True, exist_ok=True)

NUMERIC_BOUNDS = {
	"Temperature_C": (-50, 300),
	"Vibration_mms": (0, 200),
	"Sound_dB": (0, 200),
	"Oil_Level_pct": (0, 100),
	"Coolant_Level_pct": (0, 100),
	"Power_Consumption_kW": (0, 10000),
	"Operational_Hours": (0, 1_000_000)
}


def main():
	df = pd.read_csv(RAW_PATH, low_memory=False)

	report = {}
	report["shape"] = list(df.shape)
	report["columns"] = df.columns.tolist()
	report["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
	report["missing_counts"] = {c: int(df[c].isna().sum()) for c in df.columns}
	report["duplicate_rows"] = int(df.duplicated().sum())

	# Range checks
	range_issues = {}
	for col, (lo, hi) in NUMERIC_BOUNDS.items():
		if col in df.columns:
			bad = df[(df[col] < lo) | (df[col] > hi)]
			range_issues[col] = int(len(bad))
	report["range_issues"] = range_issues

	with open(REPORT_JSON, "w") as f:
		json.dump(report, f, indent=2)

	# Markdown summary
	lines = []
	lines.append("# Data Quality Report\n")
	lines.append(f"- Shape: {df.shape}\n")
	lines.append("- Columns: " + ", ".join(df.columns) + "\n\n")
	lines.append("## Missing Values\n")
	for c, n in report["missing_counts"].items():
		if n > 0:
			lines.append(f"- {c}: {n}\n")
	if not any(n > 0 for n in report["missing_counts"].values()):
		lines.append("- None\n")
	lines.append("\n## Duplicate Rows\n")
	lines.append(f"- Count: {report['duplicate_rows']}\n")
	lines.append("\n## Range Issues\n")
	for c, n in range_issues.items():
		lines.append(f"- {c}: {n} out-of-range rows\n")

	REPORT_MD.write_text("".join(lines), encoding="utf-8")
	print("[INFO] Saved:", REPORT_JSON)
	print("[INFO] Saved:", REPORT_MD)


if __name__ == "__main__":
	main()
