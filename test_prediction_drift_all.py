import gc

from src.preprocessing_v2 import load_dataset, prepare_datasets
from src.prediction_drift_detection import detect_prediction_drift

DATASETS = [
    {
        "name": "Bank Marketing",
        "baseline": "data/bank_marketing.csv",
        "production": "data/bank_marketing_new.csv",
        "target": "deposit",
        "model": "models/bank_marketing_model.pkl",
        "report": "reports/bank_marketing_prediction_drift.json",
    },
    {
        "name": "Credit Card Fraud",
        "baseline": "data/creditcard.csv",
        "production": "data/creditcard_new.csv",
        "target": "Class",
        "model": "models/creditcard_model.pkl",
        "report": "reports/creditcard_prediction_drift.json",
    },
    {
        "name": "Telecom Churn",
        "baseline": "data/teleco_churn.csv",
        "production": "data/teleco_churn_new.csv",
        "target": "Churn",
        "model": "models/telecom_churn_model.pkl",
        "report": "reports/telecom_churn_prediction_drift.json",
    },
]

for config in DATASETS:
    print("\n" + "=" * 60)
    print(f"TESTING: {config['name']}")
    print("=" * 60)

    try:
        baseline = load_dataset(
            config["baseline"],
            target_col=config["target"]
        )

        production = load_dataset(
            config["production"],
            target_col=config["target"]
        )

        x_old, y_old, x_new, y_new, preprocessor = prepare_datasets(
            baseline,
            production,
            target_col=config["target"]
        )

        result = detect_prediction_drift(
            x_old,
            x_new,
            config["model"],
            config["report"]
        )

        print("RESULT:", result["summary"])

    except Exception as error:
        print(f"FAILED: {type(error).__name__}: {error}")

    finally:
        for variable in [
            "baseline", "production", "x_old", "y_old",
            "x_new", "y_new", "preprocessor", "result"
        ]:
            if variable in locals():
                del locals()[variable]

        gc.collect()