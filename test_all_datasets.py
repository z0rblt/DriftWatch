
import pandas as pd
import json

from src.data_drift_report_generator import generate_data_drift_report

datasets = {
    "adult_income": {
        "baseline": "data/adult_income.csv",
        "production": "data/adult_income_new.csv"
    },
    "bank_marketing": {
        "baseline": "data/bank_marketing.csv",
        "production": "data/bank_marketing_new.csv"
    },
    "creditcard": {
        "baseline": "data/creditcard.csv",
        "production": "data/creditcard_new.csv"
    },
    "telecom_churn": {
        "baseline": "data/teleco_churn.csv",
        "production": "data/teleco_churn_new.csv"
    }
}

target_columns = {
    "adult_income": "income",
    "bank_marketing": "deposit",
    "creditcard": "Class",
    "telecom_churn": "Churn"
}

for name, paths in datasets.items():

    print("\n" + "=" * 60)
    print("TESTING:", name.upper())
    print("=" * 60)

    baseline_df = pd.read_csv(paths["baseline"], na_values=["?", ""])
    production_df = pd.read_csv(paths["production"], na_values=["?", ""])

    target = target_columns[name]

    baseline_df = baseline_df.drop(columns=[target])
    production_df = production_df.drop(columns=[target])

    if name == "telecom_churn":
        baseline_df = baseline_df.drop(columns=["customerID"])
        production_df = production_df.drop(columns=["customerID"])

        baseline_df["TotalCharges"] = pd.to_numeric(
            baseline_df["TotalCharges"], errors="coerce"
        )
        production_df["TotalCharges"] = pd.to_numeric(
            production_df["TotalCharges"], errors="coerce"
        )

    production_df = production_df.reindex(
        columns=baseline_df.columns
    )

    baseline_report = {}

    for col in baseline_df.select_dtypes(include="number").columns:
        baseline_report[col] = {
            "mean": float(baseline_df[col].mean())
            if baseline_df[col].notna().any()
            else None
        }

    baseline_path = f"reports/{name}_test_baseline.json"
    output_path = f"reports/{name}_test_drift.json"

    with open(baseline_path, "w") as f:
        json.dump(baseline_report, f)

    result = generate_data_drift_report(
        baseline_df,
        production_df,
        baseline_path,
        output_path
    )

    print("Rows in baseline:", len(baseline_df))
    print("Rows in production:", len(production_df))
    print("Features analysed:", result["total_features"])
    print("Features with drift:", result["features_with_drift"])

    for feature, details in result["feature_results"].items():
        if details["drift_detected"]:
            print(
                "  DRIFT:",
                feature,
                "| Severity:",
                details["severity"]
            )

print("\nALL FOUR DATASET TESTS COMPLETED.")
