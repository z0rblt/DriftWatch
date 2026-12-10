
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ks_test import ks_drift_test
from src.psi_test import calculate_psi


# --------------------------------------------------
# 1. Load baseline statistics
# --------------------------------------------------

def load_baseline(path):
    with open(path, "r") as file:
        return json.load(file)


# --------------------------------------------------
# 2. Benjamini-Hochberg FDR correction
# --------------------------------------------------

def apply_fdr_correction(p_values, alpha=0.05):

    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    if n == 0:
        return np.array([], dtype=bool), np.array([])

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = (
        sorted_p * n / np.arange(1, n + 1)
    )

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(
        adjusted_sorted, 0, 1
    )

    adjusted_p = np.empty(n)
    adjusted_p[order] = adjusted_sorted

    rejected = adjusted_p <= alpha

    return rejected, adjusted_p


# --------------------------------------------------
# 3. Missing-value monitoring
# --------------------------------------------------

def calculate_missing_rate(series):
    return float(series.isna().mean())


# --------------------------------------------------
# 4. Total Variation Distance
# --------------------------------------------------

def calculate_tvd(baseline, production):

    baseline = baseline.fillna(
        "__MISSING__"
    ).astype(str)

    production = production.fillna(
        "__MISSING__"
    ).astype(str)

    categories = (
        set(baseline.unique())
        | set(production.unique())
    )

    baseline_dist = baseline.value_counts(
        normalize=True
    )

    production_dist = production.value_counts(
        normalize=True
    )

    distance = sum(
        abs(
            baseline_dist.get(category, 0.0)
            - production_dist.get(category, 0.0)
        )
        for category in categories
    ) / 2

    return float(distance)


# --------------------------------------------------
# 5. Categorical drift using permutation test
# --------------------------------------------------

def categorical_drift_test(
    baseline,
    production,
    permutations=1000,
    random_state=42
):

    baseline = baseline.fillna(
        "__MISSING__"
    ).astype(str)

    production = production.fillna(
        "__MISSING__"
    ).astype(str)

    if len(baseline) == 0 or len(production) == 0:
        raise ValueError(
            "Categorical drift test requires non-empty samples."
        )

    if permutations < 1:
        raise ValueError(
            "permutations must be at least 1."
        )

    observed_tvd = calculate_tvd(
        baseline, production
    )

    combined = np.concatenate([
        baseline.to_numpy(),
        production.to_numpy()
    ])

    baseline_size = len(baseline)

    rng = np.random.default_rng(random_state)

    extreme_count = 0

    for _ in range(permutations):

        shuffled = rng.permutation(combined)

        perm_baseline = pd.Series(
            shuffled[:baseline_size]
        )

        perm_production = pd.Series(
            shuffled[baseline_size:]
        )

        perm_tvd = calculate_tvd(
            perm_baseline,
            perm_production
        )

        if perm_tvd >= observed_tvd:
            extreme_count += 1

    p_value = (
        extreme_count + 1
    ) / (
        permutations + 1
    )

    return {
        "test": "permutation_test",
        "tvd": float(observed_tvd),
        "p_value": float(p_value),
        "permutations": int(permutations),
        "baseline_sample_size": int(len(baseline)),
        "production_sample_size": int(len(production))
    }


# --------------------------------------------------
# 6. Main data drift report generator
# --------------------------------------------------

def generate_data_drift_report(
    old_df,
    new_df,
    baseline_report_path,
    output_path="reports/data_drift.json"
):

    """
    Generate a feature-level data drift report.

    Numerical features:
        KS test and PSI.

    Categorical features:
        TVD and permutation test.

    All features:
        Missing-value monitoring and FDR correction.
    """

    baseline = load_baseline(
        baseline_report_path
    )

    report = {}
    p_values = []
    feature_names = []

    common_columns = [
        col for col in old_df.columns
        if col in new_df.columns
    ]

    missing_columns = [
        col for col in old_df.columns
        if col not in new_df.columns
    ]

    # ----------------------------------------------
    # Analyse individual features
    # ----------------------------------------------

    for col in common_columns:

        old_values = old_df[col]
        new_values = new_df[col]

        baseline_missing_rate = calculate_missing_rate(
            old_values
        )

        production_missing_rate = calculate_missing_rate(
            new_values
        )

        missing_rate_change = (
            production_missing_rate
            - baseline_missing_rate
        )

        feature_result = {
            "feature_type": (
                "numerical"
                if pd.api.types.is_numeric_dtype(old_values)
                else "categorical"
            ),

            "baseline_missing_rate": baseline_missing_rate,

            "production_missing_rate": production_missing_rate,

            "missing_rate_change": missing_rate_change,

            "missing_drift_detected": bool(
                missing_rate_change >= 0.05
            )
        }

        valid_old = old_values.dropna()
        valid_new = new_values.dropna()

        # ------------------------------------------
        # Numerical feature analysis
        # ------------------------------------------

        if feature_result["feature_type"] == "numerical":

            if len(valid_old) == 0 or len(valid_new) == 0:
                feature_result.update({
                    "ks_test": None,
                    "psi": None,
                    "baseline_mean": None,
                    "production_mean": None
                })

                report[col] = feature_result
                continue

            ks_result = ks_drift_test(
                valid_old,
                valid_new
            )

            psi_result = calculate_psi(
                valid_old,
                valid_new
            )

            feature_result.update({

                "ks_test": ks_result,

                "psi": psi_result,

                "baseline_mean": float(
                    valid_old.mean()
                ),

                "production_mean": float(
                    valid_new.mean()
                )
            })

            p_values.append(
                ks_result["p_value"]
            )

        # ------------------------------------------
        # Categorical feature analysis
        # ------------------------------------------

        else:

            if len(old_values) == 0 or len(new_values) == 0:
                feature_result["categorical_test"] = None
                report[col] = feature_result
                continue

            categorical_result = categorical_drift_test(
                old_values,
                new_values
            )

            feature_result["categorical_test"] = (
                categorical_result
            )

            p_values.append(
                categorical_result["p_value"]
            )

        report[col] = feature_result
        feature_names.append(col)

    # ----------------------------------------------
    # Multiple-testing correction
    # ----------------------------------------------

    if p_values:

        rejected, adjusted_p_values = apply_fdr_correction(
            p_values,
            alpha=0.05
        )

        for index, col in enumerate(feature_names):

            report[col]["adjusted_p_value"] = float(
                adjusted_p_values[index]
            )

            report[col]["statistical_drift_detected"] = bool(
                rejected[index]
            )

    # ----------------------------------------------
    # Practical severity thresholds
    # ----------------------------------------------

    PSI_MODERATE = 0.10
    PSI_HIGH = 0.20

    TVD_MODERATE = 0.10
    TVD_HIGH = 0.30

    MISSING_RATE_THRESHOLD = 0.05

    for col, result in report.items():

        statistical_drift = result.get(
            "statistical_drift_detected",
            False
        )

        # Numerical severity
        if result["feature_type"] == "numerical":

            psi = result.get("psi")

            if psi is None:
                severity = "low"

            elif psi >= PSI_HIGH:
                severity = "high"

            elif psi >= PSI_MODERATE:
                severity = "moderate"

            else:
                severity = "low"

        # Categorical severity
        else:

            categorical_result = result.get(
                "categorical_test"
            )

            if categorical_result is None:
                tvd = 0.0
            else:
                tvd = categorical_result["tvd"]

            if tvd >= TVD_HIGH:
                severity = "high"

            elif tvd >= TVD_MODERATE:
                severity = "moderate"

            else:
                severity = "low"

        result["severity"] = severity

        result["statistical_drift_detected"] = bool(
            statistical_drift
        )

        result["missing_drift_detected"] = bool(
            result["missing_rate_change"]
            >= MISSING_RATE_THRESHOLD
        )

        result["drift_detected"] = bool(
            (
                statistical_drift
                and severity != "low"
            )
            or result["missing_drift_detected"]
        )

    # ----------------------------------------------
    # Overall report summary
    # ----------------------------------------------

    summary = {

        "total_features": len(report),

        "features_with_drift": sum(
            result["drift_detected"]
            for result in report.values()
        ),

        "features_with_statistical_drift": sum(
            result["statistical_drift_detected"]
            for result in report.values()
        ),

        "features_with_missing_drift": sum(
            result["missing_drift_detected"]
            for result in report.values()
        ),

        "severity_counts": {

            "high": sum(
                result["severity"] == "high"
                for result in report.values()
            ),

            "moderate": sum(
                result["severity"] == "moderate"
                for result in report.values()
            ),

            "low": sum(
                result["severity"] == "low"
                for result in report.values()
            )
        },

        "missing_features": missing_columns,

        "feature_results": report
    }

    # ----------------------------------------------
    # Save JSON report
    # ----------------------------------------------

    output = Path(output_path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output, "w") as file:
        json.dump(summary, file, indent=4)

    # ----------------------------------------------
    # Display summary
    # ----------------------------------------------

    print("\nData drift report generated.")

    print(
        "Features analysed:",
        summary["total_features"]
    )

    print(
        "Features with detected drift:",
        summary["features_with_drift"]
    )

    print(
        "Features with statistical drift:",
        summary["features_with_statistical_drift"]
    )

    print(
        "Features with missing-value drift:",
        summary["features_with_missing_drift"]
    )

    print(
        "Severity breakdown:",
        summary["severity_counts"]
    )

    print(
        "Missing production features:",
        missing_columns
    )

    print(
        "Report saved to:",
        output
    )

    return summary
