
import numpy as np
from scipy.stats import ks_2samp


def ks_drift_test(old_col, new_col, threshold=0.05):
    """
    Compare two numerical distributions using the
    two-sample Kolmogorov-Smirnov test.

    Missing and non-finite values are excluded.
    """

    old_values = np.asarray(old_col, dtype=float).ravel()
    new_values = np.asarray(new_col, dtype=float).ravel()

    old_values = old_values[np.isfinite(old_values)]
    new_values = new_values[np.isfinite(new_values)]

    if len(old_values) == 0 or len(new_values) == 0:
        raise ValueError(
            "KS test requires non-empty valid samples "
            "in both datasets."
        )

    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")

    result = ks_2samp(
        old_values,
        new_values,
        alternative="two-sided",
        method="auto"
    )

    statistic = float(result.statistic)
    p_value = float(result.pvalue)

    return {
        "ks_statistic": statistic,
        "p_value": p_value,
        "drift_detected": bool(p_value < threshold),
        "significance_threshold": float(threshold),
        "baseline_sample_size": int(len(old_values)),
        "production_sample_size": int(len(new_values))
    }
