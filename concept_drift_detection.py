
import os
import json

import numpy as np

from sklearn.metrics import accuracy_score

from src.model_adapter import ModelAdapter


def detect_concept_drift(
    x_new,
    y_new,
    model_path,
    baseline_metrics_path,
    report_path="reports/concept_drift.json"
):
    """
    Detect potential concept drift by comparing
    production accuracy against baseline accuracy.

    Uses ModelAdapter for unified model interaction.

    A relative accuracy decline of 10% or more
    triggers a concept drift alert.
    """

    # --------------------------------------------------
    # 1. Validate production data
    # --------------------------------------------------

    if len(x_new) != len(y_new):
        raise ValueError(
            "Production features and labels must have equal row counts."
        )

    if len(x_new) == 0:
        raise ValueError(
            "Production dataset cannot be empty."
        )

    # --------------------------------------------------
    # 2. Load model through ModelAdapter
    # --------------------------------------------------

    adapter = ModelAdapter.load_model(model_path)

    metadata = adapter.get_metadata()

    # --------------------------------------------------
    # 3. Generate predictions
    # --------------------------------------------------

    predictions = adapter.predict(x_new)

    if len(predictions) != len(y_new):
        raise ValueError(
            "Predictions and production labels must have equal lengths."
        )

    # --------------------------------------------------
    # 4. Calculate production accuracy
    # --------------------------------------------------

    new_accuracy = accuracy_score(
        y_new,
        predictions
    )

    # --------------------------------------------------
    # 5. Load baseline metrics
    # --------------------------------------------------

    if not os.path.exists(baseline_metrics_path):
        raise FileNotFoundError(
            f"Baseline metrics file not found: {baseline_metrics_path}"
        )

    with open(baseline_metrics_path, "r") as file:
        baseline = json.load(file)

    if "baseline_accuracy" not in baseline:
        raise KeyError(
            "Baseline metrics file does not contain baseline_accuracy."
        )

    baseline_accuracy = float(
        baseline["baseline_accuracy"]
    )

    # --------------------------------------------------
    # 6. Compare baseline and production accuracy
    # --------------------------------------------------

    accuracy_change = (
        new_accuracy - baseline_accuracy
    )

    if baseline_accuracy > 0:
        relative_change = (
            accuracy_change / baseline_accuracy
        )
    else:
        relative_change = None

    drift_detected = (
        relative_change is not None
        and relative_change <= -0.10
    )

    # --------------------------------------------------
    # 7. Generate concept drift report
    # --------------------------------------------------

    result = {
        "model_path": model_path,
        "model_type": metadata["model_type"],

        "baseline_accuracy": float(
            baseline_accuracy
        ),

        "production_accuracy": float(
            new_accuracy
        ),

        "absolute_accuracy_change": float(
            accuracy_change
        ),

        "relative_accuracy_change_percent": (
            float(relative_change * 100)
            if relative_change is not None
            else None
        ),

        "production_sample_size": int(
            len(y_new)
        ),

        "concept_drift_detected": bool(
            drift_detected
        ),

        "severity": (
            "high" if drift_detected else "none"
        )
    }

    # --------------------------------------------------
    # 8. Save report
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(report_path) or ".",
        exist_ok=True
    )

    with open(report_path, "w") as file:
        json.dump(result, file, indent=4)

    # --------------------------------------------------
    # 9. Display results
    # --------------------------------------------------

    print("\nConcept drift report generated.")

    print("Model type:", metadata["model_type"])
    print("Baseline accuracy:", round(baseline_accuracy, 4))
    print("Production accuracy:", round(new_accuracy, 4))

    print(
        "Relative accuracy change:",
        (
            f"{relative_change * 100:.2f}%"
            if relative_change is not None
            else "Not calculable"
        )
    )

    if drift_detected:
        print("\nConcept drift detected.")
    else:
        print("\nNo concept drift detected.")

    print("Report saved to:", report_path)

    return result
