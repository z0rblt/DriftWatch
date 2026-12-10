
import json
import os
import re

import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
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


def train_model(inputs, target, dataset_name="default"):
    """
    Train a Random Forest classifier and evaluate it using
    metrics appropriate for imbalanced classification.
    """

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # Validate target classes.
    class_counts = target.value_counts()

    if len(class_counts) < 2:
        raise ValueError("Training requires at least two target classes.")

    if class_counts.min() < 2:
        raise ValueError(
            "Each target class must contain at least two samples "
            "for stratified splitting."
        )

    # Stratified split preserves class proportions.
    inputs_train, inputs_test, target_train, target_test = train_test_split(
        inputs,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target
    )

    # Train model.
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1
    )

    print(f"Training model for {dataset_name}...", flush=True)

    model.fit(inputs_train, target_train)

    # Generate predictions.
    predictions = model.predict(inputs_test)
    probabilities = model.predict_proba(inputs_test)

    # Core classification metrics.
    accuracy = accuracy_score(target_test, predictions)

    metrics = {
        "dataset": dataset_name,
        "baseline_accuracy": float(accuracy),
        "precision_macro": float(
            precision_score(
                target_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                target_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                target_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                target_test, predictions,
                average="weighted", zero_division=0
            )
        ),
        "classification_report": classification_report(
            target_test,
            predictions,
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            target_test, predictions
        ).tolist(),
        "class_distribution": {
            str(label): int(count)
            for label, count in class_counts.items()
        }
    }

    # ROC-AUC and PR-AUC.
    if len(model.classes_) == 2:
        positive_class = model.classes_[1]
        binary_target = (target_test == positive_class).astype(int)

        metrics["roc_auc"] = float(
            roc_auc_score(binary_target, probabilities[:, 1])
        )

        metrics["pr_auc"] = float(
            average_precision_score(binary_target, probabilities[:, 1])
        )

    else:
        metrics["roc_auc_macro_ovr"] = float(
            roc_auc_score(
                target_test,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=model.classes_
            )
        )

    # Keep the default filenames compatible with the old project.
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", dataset_name)

    model_path = (
        "models/model.pkl"
        if dataset_name == "default"
        else f"models/{safe_name}_model.pkl"
    )

    metrics_path = (
        "reports/baseline_metrics.json"
        if dataset_name == "default"
        else f"reports/{safe_name}_baseline_metrics.json"
    )

    joblib.dump(model, model_path)

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nModel trained and saved:", model_path)
    print("Baseline metrics saved:", metrics_path)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {metrics['f1_macro']:.4f}")

    return model, inputs_train, accuracy
