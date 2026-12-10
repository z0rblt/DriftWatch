
import json
import os


def save_baseline_stats(train_inputs, dataset_name="default"):
    """
    Calculate baseline feature statistics from training data.
    """

    os.makedirs("reports", exist_ok=True)

    stats = {}

    for col in train_inputs.columns:
        series = train_inputs[col]

        stats[col] = {
            "mean": float(series.mean()),
            "std": float(series.std()) if len(series) > 1 else 0.0,
            "min": float(series.min()),
            "max": float(series.max()),
            "count": int(series.count())
        }

    filename = (
        "reports/baseline_stats.json"
        if dataset_name == "default"
        else f"reports/{dataset_name}_baseline_stats.json"
    )

    with open(filename, "w") as file:
        json.dump(stats, file, indent=4, allow_nan=False)

    print("Baseline statistics saved:", filename)
