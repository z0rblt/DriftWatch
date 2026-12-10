
import gc

from src.preprocessing_v2 import load_dataset, prepare_datasets
from src.performance_monitoring import monitor_model_performance

DATASETS = [
    {
        "name": "Bank Marketing",
        "baseline": "data/bank_marketing.csv",
        "production": "data/bank_marketing_new.csv",
        "target": "deposit",
        "model": "models/bank_marketing_model.pkl",
        "metrics": "reports/bank_marketing_baseline_metrics.json",
        "report": "reports/bank_marketing_performance.json",
    },
    {
        "name": "Credit Card Fraud",
        "baseline": "data/creditcard.csv",
        "production": "data/creditcard_new.csv",
        "target": "Class",
        "model": "models/creditcard_model.pkl",
        "metrics": "reports/creditcard_baseline_metrics.json",
        "report": "reports/creditcard_performance.json",
    },
    {
        "name": "Telecom Churn",
        "baseline": "data/teleco_churn.csv",
        "production": "data/teleco_churn_new.csv",
        "target": "Churn",
        "model": "models/telecom_churn_model.pkl",
        "metrics": "reports/telecom_churn_baseline_metrics.json",
        "report": "reports/telecom_churn_performance.json",
    },
]

for config in DATASETS:
    print("\n" + "=" * 60)
    print("TESTING:", config["name"])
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

        result = monitor_model_performance(
            x_new,
            y_new,
            config["model"],
            config["metrics"],
            config["report"]
        )

        print("\nMETRIC SEVERITIES:")

        for metric, values in result["comparison"]["comparisons"].items():
            print(
                f"{metric}: "
                f"{values['relative_change_percent']:.2f}% "
                f"({values['severity']})"
            )

    except Exception as error:
        print(
            f"FAILED: {type(error).__name__}: {error}"
        )

    finally:
        for variable in [
            "baseline", "production", "x_old", "y_old",
            "x_new", "y_new", "preprocessor", "result"
        ]:
            if variable in locals():
                del locals()[variable]

        gc.collect()
