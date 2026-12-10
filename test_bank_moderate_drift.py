
import pandas as pd
import json

from src.data_drift_report_generator import generate_data_drift_report

print("\n" + "=" * 60)
print("BANK MARKETING: MODERATE DRIFT TEST")
print("=" * 60)

# Load datasets
baseline_df = pd.read_csv(
    "data/bank_marketing.csv",
    na_values=["?", ""]
)

production_df = pd.read_csv(
    "data/bank_marketing_moderate_drift.csv",
    na_values=["?", ""]
)

# Remove target column
baseline_df = baseline_df.drop(columns=["deposit"])
production_df = production_df.drop(columns=["deposit"])

# Align production columns
production_df = production_df.reindex(
    columns=baseline_df.columns
)

# Generate baseline statistics
baseline_report = {}

for col in baseline_df.select_dtypes(include="number").columns:
    baseline_report[col] = {
        "mean": float(baseline_df[col].mean())
        if baseline_df[col].notna().any()
        else None
    }

# Save separate baseline statistics
baseline_path = "reports/bank_marketing_moderate_baseline.json"

with open(baseline_path, "w") as f:
    json.dump(baseline_report, f, indent=4)

# Generate drift report
output_path = "reports/bank_marketing_moderate_drift.json"

result = generate_data_drift_report(
    baseline_df,
    production_df,
    baseline_path,
    output_path
)

# Display results
print("\nBASELINE ROWS:", len(baseline_df))
print("PRODUCTION ROWS:", len(production_df))
print("FEATURES ANALYSED:", result["total_features"])
print("FEATURES WITH DRIFT:", result["features_with_drift"])

print("\nDETECTED DRIFT:")

for feature, details in result["feature_results"].items():
    if details["drift_detected"]:
        print(
            feature,
            "| Severity:",
            details["severity"]
        )

print("\nREPORT SAVED:", output_path)
