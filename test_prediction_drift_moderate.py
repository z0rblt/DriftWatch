
import gc

from src.preprocessing_v2 import load_dataset, prepare_datasets
from src.prediction_drift_detection import detect_prediction_drift


print("=" * 60)
print("BANK MARKETING: MODERATE PREDICTION DRIFT TEST")
print("=" * 60)

try:
    baseline = load_dataset(
        "data/bank_marketing.csv",
        target_col="deposit"
    )

    production = load_dataset(
        "data/bank_marketing_moderate_drift.csv",
        target_col="deposit"
    )

    x_old, y_old, x_new, y_new, preprocessor = prepare_datasets(
        baseline,
        production,
        target_col="deposit"
    )

    result = detect_prediction_drift(
        x_old,
        x_new,
        "models/bank_marketing_model.pkl",
        "reports/bank_marketing_moderate_prediction_drift.json"
    )

    print("\nPREDICTION DRIFT RESULTS")
    print("-" * 40)
    print(result["summary"])

    print("\nREPORT SAVED:")
    print("reports/bank_marketing_moderate_prediction_drift.json")

except Exception as error:
    print(f"FAILED: {type(error).__name__}: {error}")
    raise

finally:
    for variable in [
        "baseline", "production", "x_old", "y_old",
        "x_new", "y_new", "preprocessor", "result"
    ]:
        if variable in locals():
            del locals()[variable]

    gc.collect()
