
import json
import os

import numpy as np
import pandas as pd

from src.ks_test import ks_drift_test
from src.psi_test import calculate_psi
from src.model_adapter import ModelAdapter


def calculate_tvd(baseline, production, classes):
    """
    Calculate Total Variation Distance between two
    predicted-class distributions.
    """

    baseline_counts = pd.Series(baseline).value_counts()
    production_counts = pd.Series(production).value_counts()

    baseline_rates = np.array([
        baseline_counts.get(cls, 0) / len(baseline)
        for cls in classes
    ])

    production_rates = np.array([
        production_counts.get(cls, 0) / len(production)
        for cls in classes
    ])

    tvd = 0.5 * np.sum(
        np.abs(baseline_rates - production_rates)
    )

    return {
        "tvd": float(tvd),
        "baseline_distribution": {
            str(cls): float(rate)
            for cls, rate in zip(classes, baseline_rates)
        },
        "production_distribution": {
            str(cls): float(rate)
            for cls, rate in zip(classes, production_rates)
        }
    }


def get_severity(psi_value, tvd_value):
    """
    Classify practical prediction drift severity.
    """

    if psi_value >= 0.2 or tvd_value >= 0.3:
        return "high"

    if psi_value >= 0.1 or tvd_value >= 0.1:
        return "moderate"

    return "low"


def detect_prediction_drift(
    x_old,
    x_new,
    model_path,
    report_path="reports/prediction_drift.json"
):
    """
    Compare model prediction distributions between
    baseline and production datasets.

    Supports binary and multiclass classifiers
    through ModelAdapter.
    """

    # --------------------------------------------------
    # 1. Load model through ModelAdapter
    # --------------------------------------------------

    adapter = ModelAdapter.load_model(model_path)
    metadata = adapter.get_metadata()

    if not metadata["capabilities"]["predict_proba"]:
        raise ValueError(
            "The selected model does not support predict_proba()."
        )

    # --------------------------------------------------
    # 2. Validate and align input features
    # --------------------------------------------------

    if isinstance(x_old, pd.DataFrame) and isinstance(
        x_new, pd.DataFrame
    ):

        missing_columns = [
            col for col in x_old.columns
            if col not in x_new.columns
        ]

        extra_columns = [
            col for col in x_new.columns
            if col not in x_old.columns
        ]

        if missing_columns or extra_columns:
            raise ValueError(
                "Baseline and production feature columns differ. "
                f"Missing: {missing_columns}; "
                f"Extra: {extra_columns}"
            )

        x_new = x_new[x_old.columns]

    else:
        old_array = np.asarray(x_old)
        new_array = np.asarray(x_new)

        if old_array.ndim != 2 or new_array.ndim != 2:
            raise ValueError(
                "Baseline and production inputs must be two-dimensional."
            )

        if old_array.shape[1] != new_array.shape[1]:
            raise ValueError(
                "Baseline and production inputs have different "
                "numbers of features."
            )

    if len(x_old) == 0 or len(x_new) == 0:
        raise ValueError(
            "Baseline and production datasets must not be empty."
        )

    # --------------------------------------------------
    # 3. Generate predicted probabilities through adapter
    # --------------------------------------------------

    old_probabilities = adapter.predict_proba(x_old)
    new_probabilities = adapter.predict_proba(x_new)

    classes = np.asarray(metadata["classes"])

    if (
        old_probabilities.shape[0] != len(x_old)
        or new_probabilities.shape[0] != len(x_new)
        or old_probabilities.shape[1] != len(classes)
        or new_probabilities.shape[1] != len(classes)
    ):
        raise ValueError(
            "Unexpected prediction probability dimensions."
        )

    # --------------------------------------------------
    # 4. Monitor probability distribution for each class
    # --------------------------------------------------

    class_probability_results = {}

    for index, cls in enumerate(classes):

        old_class_probs = old_probabilities[:, index]
        new_class_probs = new_probabilities[:, index]

        ks_result = ks_drift_test(
            old_class_probs,
            new_class_probs
        )

        psi_value = calculate_psi(
            old_class_probs,
            new_class_probs
        )

        severity = get_severity(psi_value, 0)

        class_probability_results[str(cls)] = {
            "ks_test": ks_result,
            "psi": float(psi_value),
            "severity": severity,
            "statistical_drift_detected": bool(
                ks_result["p_value"] < 0.05
            ),
            "drift_detected": bool(psi_value >= 0.1)
        }

    # --------------------------------------------------
    # 5. Monitor predicted-class distribution
    # --------------------------------------------------

    old_predictions = adapter.predict(x_old)
    new_predictions = adapter.predict(x_new)

    class_distribution_result = calculate_tvd(
        old_predictions,
        new_predictions,
        classes
    )

    tvd_value = class_distribution_result["tvd"]

    class_distribution_result["severity"] = get_severity(
        0,
        tvd_value
    )

    class_distribution_result["drift_detected"] = bool(
        tvd_value >= 0.1
    )

    # --------------------------------------------------
    # 6. Overall prediction drift summary
    # --------------------------------------------------

    probability_drift_detected = any(
        result["drift_detected"]
        for result in class_probability_results.values()
    )

    class_drift_detected = (
        class_distribution_result["drift_detected"]
    )

    prediction_drift_detected = (
        probability_drift_detected
        or class_drift_detected
    )

    probability_severities = [
        result["severity"]
        for result in class_probability_results.values()
    ]

    all_severities = probability_severities + [
        class_distribution_result["severity"]
    ]

    if "high" in all_severities:
        overall_severity = "high"
    elif "moderate" in all_severities:
        overall_severity = "moderate"
    elif prediction_drift_detected:
        overall_severity = "low"
    else:
        overall_severity = "none"

    statistical_drift_count = sum(
        result["statistical_drift_detected"]
        for result in class_probability_results.values()
    )

    result = {
        "model_path": model_path,
        "model_type": metadata["model_type"],
        "model_classes": [
            str(cls) for cls in classes
        ],
        "baseline_sample_size": int(len(x_old)),
        "production_sample_size": int(len(x_new)),

        "class_probability_drift": (
            class_probability_results
        ),

        "predicted_class_distribution": (
            class_distribution_result
        ),

        "summary": {
            "number_of_classes": int(len(classes)),
            "classes_with_statistical_drift": int(
                statistical_drift_count
            ),
            "classes_with_probability_drift": int(
                sum(
                    item["drift_detected"]
                    for item in class_probability_results.values()
                )
            ),
            "predicted_class_drift_detected": bool(
                class_drift_detected
            ),
            "prediction_drift_detected": bool(
                prediction_drift_detected
            ),
            "overall_severity": overall_severity
        }
    }

    # --------------------------------------------------
    # 7. Save report
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(report_path) or ".",
        exist_ok=True
    )

    with open(report_path, "w") as f:
        json.dump(result, f, indent=4)

    print("\nPrediction drift report generated.")
    print("Model type:", metadata["model_type"])
    print("Classes monitored:", len(classes))
    print(
        "Classes with probability drift:",
        result["summary"]["classes_with_probability_drift"]
    )
    print(
        "Predicted-class distribution drift:",
        class_drift_detected
    )
    print(
        "Overall severity:",
        overall_severity
    )

    if prediction_drift_detected:
        print("\nPrediction drift detected.")
    else:
        print("\nNo prediction drift detected.")

    print("Report saved to:", report_path)

    return result
