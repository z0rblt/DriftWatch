
import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DriftWatch | ML Monitoring",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


# ============================================================
# DATASET AND REPORT CONFIGURATION
# ============================================================

DATASETS = {
    "Adult Income": {
        "key": "adult_income",
        "model": "adult_income_model.pkl",
        "data_drift": "adult_income_test_drift.json",
        "prediction_drift": "adult_income_prediction_drift.json",
        "performance": "adult_income_performance.json",
    },
    "Bank Marketing": {
        "key": "bank_marketing",
        "model": "bank_marketing_model.pkl",
        "data_drift": "bank_marketing_test_drift.json",
        "prediction_drift": "bank_marketing_prediction_drift.json",
        "performance": "bank_marketing_performance.json",
    },
    "Credit Card Fraud": {
        "key": "creditcard",
        "model": "creditcard_model.pkl",
        "data_drift": "creditcard_test_drift.json",
        "prediction_drift": "creditcard_prediction_drift.json",
        "performance": "creditcard_performance.json",
    },
    "Telecom Churn": {
        "key": "telecom_churn",
        "model": "telecom_churn_model.pkl",
        "data_drift": "telecom_churn_test_drift.json",
        "prediction_drift": "telecom_churn_prediction_drift.json",
        "performance": "telecom_churn_performance.json",
    },
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data
def load_json(filename):
    """Load a JSON report from the reports directory."""
    path = REPORTS / filename

    if not path.exists():
        return None

    try:
        with path.open("r") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return None


def percentage(value):
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def severity_label(value):
    value = str(value or "unknown").lower()

    if value == "high":
        return "🔴 High"
    if value == "moderate":
        return "🟠 Moderate"
    if value == "low":
        return "🟡 Low"
    if value == "none":
        return "🟢 None"

    return "⚪ Unknown"


def show_missing_report(report_name):
    st.warning(
        f"The report `{report_name}` is not available. "
        "Run the corresponding monitoring test to generate it."
    )


def show_metric_card(title, value, help_text=None):
    st.metric(title, value, help=help_text)


def load_selected_reports(dataset_config, experiment):
    """Load the reports associated with the selected experiment."""

    if experiment == "Moderate Drift Experiment":
        data_file = "bank_marketing_moderate_drift.json"
        prediction_file = "bank_marketing_moderate_prediction_drift.json"
        performance_file = "bank_marketing_moderate_performance.json"
        concept_file = "bank_marketing_moderate_concept_drift.json"
    else:
        data_file = dataset_config["data_drift"]
        prediction_file = dataset_config["prediction_drift"]
        performance_file = dataset_config["performance"]
        concept_file = None

    reports = {
        "data": load_json(data_file),
        "prediction": load_json(prediction_file),
        "performance": load_json(performance_file),
        "concept": load_json(concept_file) if concept_file else None,
    }

    filenames = {
        "data": data_file,
        "prediction": prediction_file,
        "performance": performance_file,
        "concept": concept_file,
    }

    return reports, filenames


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 DriftWatch")
    st.caption("Machine Learning Monitoring Platform")

    st.divider()

    st.subheader("Configuration")

    selected_dataset = st.selectbox(
        "Select Dataset",
        list(DATASETS.keys())
    )

    dataset_config = DATASETS[selected_dataset]

    if selected_dataset == "Bank Marketing":
        selected_experiment = st.selectbox(
            "Select Experiment",
            [
                "Standard Benchmark",
                "Moderate Drift Experiment"
            ]
        )
    else:
        selected_experiment = "Standard Benchmark"

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Data Drift",
            "Prediction Drift",
            "Model Performance",
            "Concept Drift",
            "Reports"
        ]
    )

    st.divider()

    st.caption("DRIFTWATCH")
    st.caption("ML Monitoring System")


# ============================================================
# LOAD REPORTS
# ============================================================

reports, filenames = load_selected_reports(
    dataset_config,
    selected_experiment
)

data_report = reports["data"]
prediction_report = reports["prediction"]
performance_report = reports["performance"]
concept_report = reports["concept"]


# ============================================================
# HEADER
# ============================================================

st.title("DriftWatch")

st.caption(
    f"Monitoring {selected_dataset} | "
    f"Model: RandomForestClassifier | "
    f"Experiment: {selected_experiment}"
)

st.divider()


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.header("Monitoring Overview")

    st.write(
        "Monitor changes in input data, model predictions, "
        "and predictive performance."
    )

    # DATA DRIFT SUMMARY

    if data_report:
        feature_alerts = data_report.get("features_with_drift", 0)
        total_features = data_report.get("total_features", 0)
        statistical_alerts = data_report.get(
            "features_with_statistical_drift", 0
        )
        severity_counts = data_report.get("severity_counts", {})

        data_status = (
            "Alerts detected" if feature_alerts > 0 else "No practical alerts"
        )
    else:
        feature_alerts = None
        total_features = None
        statistical_alerts = None
        severity_counts = {}
        data_status = "Unavailable"

    # PREDICTION DRIFT SUMMARY

    if prediction_report:
        prediction_summary = prediction_report.get("summary", {})
        prediction_severity = prediction_summary.get(
            "overall_severity", "unknown"
        )
        prediction_status = severity_label(prediction_severity)
    else:
        prediction_status = "Unavailable"

    # PERFORMANCE SUMMARY

    if performance_report:
        comparison = performance_report.get("comparison", {})
        performance_status = severity_label(
            comparison.get("overall_severity", "unknown")
        )

        metrics = performance_report.get("performance_metrics", {})
        baseline_metrics = metrics.get("baseline", {})
        production_metrics = metrics.get("production", {})

        production_accuracy = production_metrics.get("accuracy")
    else:
        performance_status = "Unavailable"
        baseline_metrics = {}
        production_metrics = {}
        production_accuracy = None

    # CONCEPT DRIFT SUMMARY

    if concept_report:
        concept_detected = concept_report.get(
            "concept_drift_detected", False
        )
        concept_status = (
            "🔴 Detected" if concept_detected else "🟢 None"
        )
    else:
        concept_status = "Unavailable"

    # TOP-LEVEL METRICS

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric_card(
            "Practical Data Drift Alerts",
            feature_alerts if feature_alerts is not None else "N/A"
        )

    with col2:
        show_metric_card(
            "Prediction Drift",
            prediction_status
        )

    with col3:
        show_metric_card(
            "Production Accuracy",
            percentage(production_accuracy)
            if production_accuracy is not None else "N/A"
        )

    with col4:
        show_metric_card(
            "Concept Drift",
            concept_status
        )

    st.divider()

    # MONITORING STATUS

    st.subheader("Monitoring Status")

    status_col1, status_col2 = st.columns(2)

    with status_col1:
        st.markdown("#### Data Drift")

        if data_report:
            st.write(f"Features monitored: **{total_features}**")
            st.write(f"Statistically significant features: **{statistical_alerts}**")
            st.write(f"Practical drift alerts: **{feature_alerts}**")

            st.caption("Severity distribution")

            st.json(severity_counts)
        else:
            show_missing_report(filenames["data"])

        st.markdown("#### Prediction Drift")

        if prediction_report:
            st.write(
                "Overall severity: "
                f"**{prediction_summary.get('overall_severity', 'unknown').title()}**"
            )
            st.write(
                "Classes with probability drift: "
                f"**{prediction_summary.get('classes_with_probability_drift', 0)}**"
            )
        else:
            show_missing_report(filenames["prediction"])

    with status_col2:
        st.markdown("#### Model Performance")

        if performance_report:
            st.write(
                "Performance degradation: "
                f"**{comparison.get('performance_degradation_detected', False)}**"
            )
            st.write(
                "Overall severity: "
                f"**{comparison.get('overall_severity', 'unknown').title()}**"
            )
        else:
            show_missing_report(filenames["performance"])

        st.markdown("#### Concept Drift")

        if concept_report:
            st.write(
                f"Baseline accuracy: "
                f"**{percentage(concept_report.get('baseline_accuracy'))}**"
            )
            st.write(
                f"Production accuracy: "
                f"**{percentage(concept_report.get('production_accuracy'))}**"
            )
            st.write(
                f"Relative change: "
                f"**{concept_report.get('relative_accuracy_change_percent', 0):.2f}%**"
            )
        else:
            st.info(
                "No matching concept-drift report is available "
                "for this dataset and experiment."
            )

    st.divider()

    st.caption(
        "Statistical significance and practical drift are separate "
        "monitoring signals. An individual statistical test does not "
        "automatically indicate an operational drift alert."
    )


# ============================================================
# DATA DRIFT
# ============================================================

elif page == "Data Drift":

    st.header("Data Drift Monitoring")

    if not data_report:
        show_missing_report(filenames["data"])

    else:
        st.write(
            "Feature-level monitoring using KS tests, PSI, "
            "missing-value analysis and severity classification."
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Features",
            data_report.get("total_features", 0)
        )

        col2.metric(
            "Practical Drift Alerts",
            data_report.get("features_with_drift", 0)
        )

        col3.metric(
            "Statistical Drift",
            data_report.get("features_with_statistical_drift", 0)
        )

        col4.metric(
            "Missing-Value Drift",
            data_report.get("features_with_missing_drift", 0)
        )

        st.divider()

        st.subheader("Severity Distribution")

        severity_counts = data_report.get("severity_counts", {})

        severity_df = pd.DataFrame(
            {
                "Severity": list(severity_counts.keys()),
                "Features": list(severity_counts.values())
            }
        )

        if not severity_df.empty:
            st.bar_chart(
                severity_df.set_index("Severity")
            )

        st.divider()

        st.subheader("Feature-Level Analysis")

        feature_results = data_report.get("feature_results", {})

        rows = []

        for feature, details in feature_results.items():

            ks = details.get("ks_test", {})

            rows.append({
                "Feature": feature,
                "Type": details.get("feature_type", "unknown"),
                "KS Statistic": ks.get("ks_statistic"),
                "KS p-value": ks.get("p_value"),
                "Adjusted p-value": details.get("adjusted_p_value"),
                "PSI": details.get("psi"),
                "Baseline Mean": details.get("baseline_mean"),
                "Production Mean": details.get("production_mean"),
                "Baseline Missing %": (
                    details.get("baseline_missing_rate", 0) * 100
                ),
                "Production Missing %": (
                    details.get("production_missing_rate", 0) * 100
                ),
                "Statistical Drift": details.get(
                    "statistical_drift_detected", False
                ),
                "Practical Drift": details.get("drift_detected", False),
                "Missing Drift": details.get("missing_drift_detected", False),
                "Severity": details.get("severity", "unknown"),
            })

        feature_df = pd.DataFrame(rows)

        if not feature_df.empty:

            practical_only = st.checkbox(
                "Show only features with practical drift alerts",
                value=False
            )

            display_df = feature_df

            if practical_only:
                display_df = feature_df[
                    feature_df["Practical Drift"] == True
                ]

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Feature Analysis CSV",
                feature_df.to_csv(index=False),
                file_name=f"{dataset_config['key']}_feature_drift.csv",
                mime="text/csv"
            )

            st.divider()

            st.subheader("Feature PSI Distribution")

            psi_df = feature_df[
                ["Feature", "PSI"]
            ].dropna().set_index("Feature")

            if not psi_df.empty:
                st.bar_chart(psi_df)

        else:
            st.info("No feature-level results are available.")

        st.divider()

        st.subheader("Missing Features")

        missing_features = data_report.get("missing_features", [])

        if missing_features:
            st.warning(", ".join(missing_features))
        else:
            st.success("No missing production features detected.")


# ============================================================
# PREDICTION DRIFT
# ============================================================

elif page == "Prediction Drift":

    st.header("Prediction Drift Monitoring")

    if not prediction_report:
        show_missing_report(filenames["prediction"])

    else:
        summary = prediction_report.get("summary", {})

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Classes Monitored",
            summary.get("number_of_classes", 0)
        )

        col2.metric(
            "Statistical Drift",
            summary.get("classes_with_statistical_drift", 0)
        )

        col3.metric(
            "Probability Drift",
            summary.get("classes_with_probability_drift", 0)
        )

        col4.metric(
            "Overall Severity",
            str(summary.get("overall_severity", "unknown")).title()
        )

        st.divider()

        st.subheader("Class Probability Drift")

        probability_results = prediction_report.get(
            "class_probability_drift", {}
        )

        rows = []

        for class_name, details in probability_results.items():

            ks = details.get("ks_test", {})

            rows.append({
                "Class": class_name,
                "KS Statistic": ks.get("ks_statistic"),
                "KS p-value": ks.get("p_value"),
                "PSI": details.get("psi"),
                "Statistical Drift": details.get(
                    "statistical_drift_detected", False
                ),
                "Practical Drift": details.get("drift_detected", False),
                "Severity": details.get("severity", "unknown")
            })

        if rows:
            probability_df = pd.DataFrame(rows)

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Class Probability PSI")

            psi_chart = probability_df[
                ["Class", "PSI"]
            ].dropna().set_index("Class")

            if not psi_chart.empty:
                st.bar_chart(psi_chart)

        st.divider()

        st.subheader("Predicted Class Distribution")

        distribution = prediction_report.get(
            "predicted_class_distribution", {}
        )

        st.metric(
            "Total Variation Distance",
            f"{distribution.get('tvd', 0):.4f}"
        )

        st.write(
            f"Distribution severity: "
            f"**{distribution.get('severity', 'unknown').title()}**"
        )

        baseline_distribution = distribution.get(
            "baseline_distribution", {}
        )

        production_distribution = distribution.get(
            "production_distribution", {}
        )

        distribution_classes = list(
            dict.fromkeys(
                list(baseline_distribution.keys())
                + list(production_distribution.keys())
            )
        )

        distribution_df = pd.DataFrame({
            "Class": distribution_classes,
            "Baseline": [
                baseline_distribution.get(c, 0)
                for c in distribution_classes
            ],
            "Production": [
                production_distribution.get(c, 0)
                for c in distribution_classes
            ]
        })

        if not distribution_df.empty:

            st.dataframe(
                distribution_df,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                distribution_df.set_index("Class")
            )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header("Model Performance Monitoring")

    if not performance_report:
        show_missing_report(filenames["performance"])

    else:
        performance = performance_report.get(
            "performance_metrics", {}
        )

        baseline = performance.get("baseline", {})
        production = performance.get("production", {})

        comparison = performance_report.get("comparison", {})
        comparisons = comparison.get("comparisons", {})

        st.subheader("Performance Summary")

        metric_names = [
            ("Accuracy", "accuracy"),
            ("Macro Precision", "precision_macro"),
            ("Macro Recall", "recall_macro"),
            ("Macro F1", "f1_macro"),
            ("Weighted F1", "f1_weighted"),
            ("ROC-AUC", "roc_auc"),
            ("PR-AUC", "pr_auc"),
        ]

        available_metrics = [
            item for item in metric_names
            if item[1] in baseline and item[1] in production
        ]

        metric_columns = st.columns(4)

        for index, (label, key) in enumerate(available_metrics):

            with metric_columns[index % 4]:
                st.metric(
                    label,
                    percentage(production.get(key)),
                    delta=(
                        f"{comparisons.get(key, {}).get('relative_change_percent', 0):+.2f}%"
                        if key in comparisons else None
                    )
                )

        st.divider()

        st.subheader("Baseline vs Production")

        comparison_rows = []

        for label, key in metric_names:

            if key not in baseline or key not in production:
                continue

            comparison_detail = comparisons.get(key, {})

            comparison_rows.append({
                "Metric": label,
                "Baseline": baseline[key],
                "Production": production[key],
                "Absolute Change": comparison_detail.get("absolute_change"),
                "Relative Change (%)": comparison_detail.get(
                    "relative_change_percent"
                ),
                "Severity": comparison_detail.get("severity", "unknown")
            })

        comparison_df = pd.DataFrame(comparison_rows)

        if not comparison_df.empty:

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            chart_df = comparison_df[
                ["Metric", "Baseline", "Production"]
            ].set_index("Metric")

            st.subheader("Metric Comparison")
            st.bar_chart(chart_df)

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix: Baseline")

            matrix = baseline.get("confusion_matrix")

            if matrix:
                classes = list(
                    baseline.get("class_distribution", {}).keys()
                )

                st.dataframe(
                    pd.DataFrame(
                        matrix,
                        index=classes or None,
                        columns=classes or None
                    ),
                    use_container_width=True
                )
            else:
                st.info("Baseline confusion matrix unavailable.")

        with col2:
            st.subheader("Confusion Matrix: Production")

            matrix = production.get("confusion_matrix")

            if matrix:
                classes = list(
                    production.get("class_distribution", {}).keys()
                )

                st.dataframe(
                    pd.DataFrame(
                        matrix,
                        index=classes or None,
                        columns=classes or None
                    ),
                    use_container_width=True
                )
            else:
                st.info("Production confusion matrix unavailable.")

        st.divider()

        st.subheader("Performance Degradation Status")

        if comparison.get("performance_degradation_detected", False):
            st.error(
                "Performance degradation detected. "
                "Review the affected metrics."
            )
        else:
            st.success(
                "No significant performance degradation detected "
                "by the configured thresholds."
            )

        st.write(
            f"Overall severity: "
            f"**{comparison.get('overall_severity', 'unknown').title()}**"
        )


# ============================================================
# CONCEPT DRIFT
# ============================================================

elif page == "Concept Drift":

    st.header("Concept Drift Monitoring")

    if not concept_report:

        st.info(
            "A matching concept-drift report is not currently available "
            "for this dataset and experiment. The current concept-drift "
            "evaluation has been implemented and tested for the "
            "Bank Marketing moderate-drift experiment."
        )

    else:

        st.write(
            "Performance-based monitoring that checks whether "
            "the model's predictive accuracy has deteriorated."
        )

        baseline_accuracy = concept_report.get("baseline_accuracy")
        production_accuracy = concept_report.get("production_accuracy")

        relative_change = concept_report.get(
            "relative_accuracy_change_percent", 0
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Baseline Accuracy",
            percentage(baseline_accuracy)
        )

        col2.metric(
            "Production Accuracy",
            percentage(production_accuracy)
        )

        col3.metric(
            "Relative Accuracy Change",
            f"{relative_change:+.2f}%"
        )

        st.divider()

        st.subheader("Accuracy Comparison")

        accuracy_df = pd.DataFrame({
            "Dataset": ["Baseline", "Production"],
            "Accuracy": [
                baseline_accuracy,
                production_accuracy
            ]
        }).set_index("Dataset")

        st.bar_chart(accuracy_df)

        st.divider()

        st.subheader("Concept Drift Status")

        if concept_report.get("concept_drift_detected", False):
            st.error("Concept drift detected.")
        else:
            st.success("No concept drift detected.")

        st.write(
            f"Severity: **{concept_report.get('severity', 'unknown').title()}**"
        )

        st.caption(
            "This implementation uses a performance-decline threshold "
            "as an indicator of possible concept drift. A performance "
            "change alone does not prove a change in P(Y|X)."
        )


# ============================================================
# REPORTS
# ============================================================

elif page == "Reports":

    st.header("Monitoring Reports")

    st.write(
        "Inspect and download the JSON reports generated "
        "by the monitoring modules."
    )

    report_options = {
        "Data Drift": filenames["data"],
        "Prediction Drift": filenames["prediction"],
        "Model Performance": filenames["performance"],
        "Concept Drift": filenames["concept"],
    }

    for title, filename in report_options.items():

        if not filename:
            continue

        with st.expander(title):

            report = load_json(filename)

            if report is None:
                st.warning(f"{filename} is unavailable.")
                continue

            st.caption(filename)

            st.json(report)

            st.download_button(
                f"Download {title} JSON",
                data=json.dumps(report, indent=4),
                file_name=filename,
                mime="application/json",
                key=f"download_{title}"
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "DriftWatch | Machine Learning Monitoring Platform"
)

st.caption(
    "Monitoring results are based on the generated baseline "
    "and production evaluation reports. Synthetic experiments "
    "should not be interpreted as live production monitoring."
)
