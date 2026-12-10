
import json
from sklearn.model_selection import train_test_split

from src.preprocessing_v2 import load_dataset, prepare_datasets
from src.concept_drift_detection import detect_concept_drift

print("=" * 60)
print("BANK MARKETING: MODERATE CONCEPT DRIFT TEST")
print("=" * 60)

TARGET = "deposit"

# Load baseline and simulated production datasets
baseline_df = load_dataset("data/bank_marketing.csv", TARGET)
production_df = load_dataset(
    "data/bank_marketing_moderate_drift.csv", TARGET
)

# Fit preprocessing on baseline and transform both datasets
X_base, y_base, X_prod, y_prod, _ = prepare_datasets(
    baseline_df, production_df, TARGET
)

# Create independent, stratified 80/20 test splits
_, X_base_test, _, y_base_test = train_test_split(
    X_base,
    y_base,
    test_size=0.2,
    random_state=42,
    stratify=y_base
)

_, X_prod_test, _, y_prod_test = train_test_split(
    X_prod,
    y_prod,
    test_size=0.2,
    random_state=42,
    stratify=y_prod
)

# Read the saved baseline metrics
with open("reports/bank_marketing_baseline_metrics.json") as f:
    baseline_metrics = json.load(f)

print(f"\nBaseline test samples: {len(X_base_test)}")
print(f"Production test samples: {len(X_prod_test)}")
print(
    f"Saved baseline accuracy: "
    f"{baseline_metrics['baseline_accuracy']:.4f}"
)

# Run concept drift monitoring on the production test split
result = detect_concept_drift(
    X_prod_test,
    y_prod_test,
    model_path="models/bank_marketing_model.pkl",
    baseline_metrics_path="reports/bank_marketing_baseline_metrics.json",
    report_path="reports/bank_marketing_moderate_concept_drift.json"
)

print("\nCONCEPT DRIFT RESULTS")
print("-" * 40)
print(f"Baseline accuracy: {result['baseline_accuracy']:.4f}")
print(f"Production accuracy: {result['production_accuracy']:.4f}")
print(
    f"Relative accuracy change: "
    f"{result['relative_accuracy_change_percent']:.2f}%"
)
print(f"Concept drift detected: {result['concept_drift_detected']}")
print(f"Overall severity: {result['severity']}")
print("\nReport saved successfully.")
