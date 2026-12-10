
import gc
import json

from sklearn.model_selection import train_test_split

from src.preprocessing_v2 import load_dataset, prepare_datasets
from src.performance_monitoring import (
    calculate_performance_metrics,
    compare_metrics
)

import joblib


print("=" * 60)
print("BANK MARKETING: MODERATE DRIFT PERFORMANCE TEST")
print("=" * 60)

try:
    # Load baseline and moderate production datasets.
    baseline = load_dataset(
        "data/bank_marketing.csv",
        target_col="deposit"
    )

    production = load_dataset(
        "data/bank_marketing_moderate_drift.csv",
        target_col="deposit"
    )

    # Apply identical preprocessing.
    x_old, y_old, x_new, y_new, preprocessor = prepare_datasets(
        baseline,
        production,
        target_col="deposit"
    )

    # Reproduce the original baseline training evaluation split.
    x_old_train, x_old_test, y_old_train, y_old_test = train_test_split(
        x_old,
        y_old,
        test_size=0.2,
        random_state=42,
        stratify=y_old
    )

    # Create an equivalent production evaluation split.
    x_new_train, x_new_test, y_new_train, y_new_test = train_test_split(
        x_new,
        y_new,
        test_size=0.2,
        random_state=42,
        stratify=y_new
    )

    # Load the already-trained model.
    model = joblib.load("models/bank_marketing_model.pkl")

    # Evaluate the same model on both held-out datasets.
    baseline_metrics = calculate_performance_metrics(
        model,
        x_old_test,
        y_old_test
    )

    production_metrics = calculate_performance_metrics(
        model,
        x_new_test,
        y_new_test
    )

    # Compare equivalent evaluation samples.
    comparison = compare_metrics(
        baseline_metrics,
        production_metrics
    )

    result = {
        "dataset": "Bank Marketing Moderate Drift",
        "model_path": "models/bank_marketing_model.pkl",
        "evaluation_method": {
            "test_size": 0.2,
            "random_state": 42,
            "stratified": True,
            "same_model": True,
            "same_preprocessing": True
        },
        "sample_sizes": {
            "baseline_test": len(x_old_test),
            "production_test": len(x_new_test)
        },
        "performance_metrics": {
            "baseline": baseline_metrics,
            "production": production_metrics
        },
        "comparison": comparison
    }

    report_path = (
        "reports/bank_marketing_moderate_performance.json"
    )

    with open(report_path, "w") as file:
        json.dump(result, file, indent=4)

    print("\nBASELINE TEST SAMPLES:", len(x_old_test))
    print("PRODUCTION TEST SAMPLES:", len(x_new_test))

    print("\nPERFORMANCE COMPARISON")
    print("-" * 60)

    for metric, values in comparison["comparisons"].items():
        print(
            f"{metric:20} "
            f"Baseline: {values['baseline']:.4f} | "
            f"Production: {values['production']:.4f} | "
            f"Change: {values['relative_change_percent']:.2f}% | "
            f"Severity: {values['severity']}"
        )

    print("\nOVERALL SEVERITY:", comparison["overall_severity"])
    print(
        "PERFORMANCE DEGRADATION:",
        comparison["performance_degradation_detected"]
    )

    print("\nREPORT SAVED:", report_path)

except Exception as error:
    print(f"\nFAILED: {type(error).__name__}: {error}")
    raise

finally:
    gc.collect()
