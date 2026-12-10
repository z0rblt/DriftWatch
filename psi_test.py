
import numpy as np


def calculate_psi(expected, actual, bins=10, epsilon=1e-6):
    """
    Calculate Population Stability Index (PSI).

    Bins are derived exclusively from the baseline distribution.
    Values outside the baseline range are retained in the
    first or last bin.

    Missing and non-finite values are excluded.
    """

    expected = np.asarray(expected, dtype=float).ravel()
    actual = np.asarray(actual, dtype=float).ravel()

    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]

    if len(expected) == 0 or len(actual) == 0:
        raise ValueError(
            "PSI requires non-empty valid samples "
            "in both datasets."
        )

    if bins < 2:
        raise ValueError("bins must be at least 2.")

    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero.")

    # Build quantile-based breakpoints using baseline only.
    quantiles = np.linspace(0, 100, bins + 1)

    breakpoints = np.percentile(expected, quantiles)
    breakpoints = np.unique(breakpoints)

    if len(breakpoints) == 1:
        # Special handling for constant baseline features.
        value = breakpoints[0]
        margin = max(abs(value) * 1e-6, 1e-6)

        breakpoints = np.array([
            value - margin,
            value + margin
        ])

    # Extend the quantile boundaries to include all baseline
    # breakpoints, including minimum and maximum.
    edges = np.concatenate((
        [-np.inf],
        breakpoints,
        [np.inf]
    ))

    expected_counts = np.histogram(expected, bins=edges)[0]
    actual_counts = np.histogram(actual, bins=edges)[0]

    # Apply additive smoothing and normalize proportions.
    expected_perc = (
        expected_counts + epsilon
    ) / (
        len(expected) + epsilon * len(expected_counts)
    )

    actual_perc = (
        actual_counts + epsilon
    ) / (
        len(actual) + epsilon * len(actual_counts)
    )

    psi_values = (
        (actual_perc - expected_perc)
        * np.log(actual_perc / expected_perc)
    )

    return float(np.sum(psi_values))
