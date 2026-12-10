
import json
import os

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

from src.model_adapter import ModelAdapter


def calculate_performance_metrics(model, x, y):
    """
    Calculate classification metrics for labelled data.

    Accepts either a raw scikit-learn classifier
    or a ModelAdapter instance.
    """

    # Support both raw models and ModelAdapter instances.
    if isinstance(model, ModelAdapter):
        adapter = model
    else:
        adapter = ModelAdapter(model)

    metadata = adapter.get_metadata()

    if not metadata["capabilities"]["predict_proba"]:
        raise ValueError(
            "The selected model does not support predict_proba()."
        )

    predictions = adapter.predict(x)
    probabilities = adapter.predict_proba(x)

    classes = np.asarray(metadata["classes"])
    y = np.asarray(y)

    if len(predictions) != len(y):
        raise ValueError(
            "Predictions and target arrays must have equal lengths."
        )

    if probabilities.shape[0] != len(y):
        raise ValueError(
            "Probability and target arrays must have equal lengths."
        )

    if probabilities.shape[1] != len(classes):
        raise ValueError(
            "Probability columns do not match the model classes."
        )

    metrics = {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "precision_macro": float(
            precision_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "f1_weighted": float(
            f1_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "classification_report": classification_report(
            y,
            predictions,
            output_dict=True,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y,
            predictions,
            labels=classes
        ).tolist(),

        "class_distribution": {
            str(label): int(count)
            for label, count in zip(
                *np.unique(y, return_counts=True)
            )
        }
    }

    # Binary classification metrics.
    if len(classes) == 2:

        positive_class = classes[1]

        binary_target = (
            y == positive_class
        ).astype(int)

        metrics["roc_auc"] = float(
            roc_auc_score(
                binary_target,
                probabilities[:, 1]
            )
        )

        metrics["pr_auc"] = float(
            average_precision_score(
                binary_target,
                probabilities[:, 1]
            )
        )

    # Multiclass classification metrics.
    else:

        metrics["roc_auc_macro_ovr"] = float(
            roc_auc_score(
                y,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=classes
            )
        )

    return metrics


def compare_metrics(
    baseline_metrics,
    production_metrics,
    moderate_threshold=0.05,
    high_threshold=0.10
):
    """
    Compare baseline and production metrics.

    A relative decline of 5% triggers a moderate alert.
    A relative decline of 10% triggers a high alert.
    """

    metric_names = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "roc_auc",
        "roc_auc_macro_ovr",
        "pr_auc"
    ]

    comparisons = {}
    degradation_levels = []

    for metric in metric_names:

        baseline_key = (
            "baseline_accuracy"
            if metric == "accuracy"
            else metric
        )

        if baseline_key not in baseline_metrics:
            continue

        if metric not in production_metrics:
            continue

        baseline_value = float(
            baseline_metrics[baseline_key]
        )

        production_value = float(
            production_metrics[metric]
        )

        absolute_change = (
            production_value - baseline_value
        )

        if baseline_value > 0:
            relative_change = (
                absolute_change / baseline_value
            )
        else:
            relative_change = None

        if relative_change is None:
            severity = "none"

        elif relative_change <= -high_threshold:
            severity = "high"

        elif relative_change <= -moderate_threshold:
            severity = "moderate"

        else:
            severity = "none"

        comparisons[metric] = {
            "baseline": baseline_value,
            "production": production_value,
            "absolute_change": float(absolute_change),

            "relative_change_percent": (
                float(relative_change * 100)
                if relative_change is not None
                else None
            ),

            "severity": severity
        }

        degradation_levels.append(severity)

    if "high" in degradation_levels:
        overall_severity = "high"

    elif "moderate" in degradation_levels:
        overall_severity = "moderate"

    else:
        overall_severity = "none"

    return {
        "comparisons": comparisons,

        "performance_degradation_detected": (
            overall_severity != "none"
        ),

        "overall_severity": overall_severity,

        "thresholds": {
            "moderate_relative_decline": moderate_threshold,
            "high_relative_decline": high_threshold
        }
    }


def monitor_model_performance(
    x_new,
    y_new,
    model_path,
    baseline_metrics_path,
    report_path="reports/performance_report.json"
):
    """
    Monitor model performance using labelled production data.

    Models are loaded through ModelAdapter.
    """

    if len(x_new) != len(y_new):
        raise ValueError(
            "Production features and labels must have equal row counts."
        )

    if len(x_new) == 0:
        raise ValueError(
            "Production dataset cannot be empty."
        )

    # Load model through the unified adapter.
    adapter = ModelAdapter.load_model(model_path)

    metadata = adapter.get_metadata()

    if not metadata["capabilities"]["predict_proba"]:
        raise ValueError(
            "Performance monitoring requires a model "
            "that supports predict_proba()."
        )

    # Load baseline performance metrics.
    if not os.path.exists(baseline_metrics_path):
        raise FileNotFoundError(
            f"Baseline metrics file not found: {baseline_metrics_path}"
        )

    with open(baseline_metrics_path, "r") as file:
        baseline_metrics = json.load(file)

    # Calculate production metrics.
    production_metrics = calculate_performance_metrics(
        adapter,
        x_new,
        y_new
    )

    # Compare baseline and production performance.
    comparison = compare_metrics(
        baseline_metrics,
        production_metrics
    )

    # Generate report.
    result = {
        "model_path": model_path,
        "model_type": metadata["model_type"],
        "baseline_metrics_path": baseline_metrics_path,

        "production_sample_size": int(len(x_new)),

        "performance_metrics": {
            "baseline": baseline_metrics,
            "production": production_metrics
        },

        "comparison": comparison
    }

    # Save report.
    os.makedirs(
        os.path.dirname(report_path) or ".",
        exist_ok=True
    )

    with open(report_path, "w") as file:
        json.dump(result, file, indent=4)

    # Display results.
    print("\nPerformance monitoring report generated.")

    print("Model type:", metadata["model_type"])
    print("Production samples:", len(x_new))

    print(
        "Overall severity:",
        comparison["overall_severity"]
    )

    if comparison["performance_degradation_detected"]:
        print("Performance degradation detected.")

    else:
        print(
            "No significant performance degradation detected."
        )

    print("Report saved to:", report_path)

    return result
