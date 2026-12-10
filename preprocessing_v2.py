
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


IDENTIFIER_COLUMNS = {
    "customerID",
}



def load_dataset(path, target_col=None):
    """Load and perform basic cleaning on a CSV dataset."""
    df = pd.read_csv(path, na_values=["?", ""])

    # Convert numeric-looking text columns to numeric.
    # Compatible with Pandas 2.x and 3.x string dtypes.
    for col in df.columns:
        if col == target_col:
            continue

        if pd.api.types.is_string_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")

            original_non_missing = df[col].notna().sum()

            if original_non_missing > 0:
                conversion_ratio = (
                    converted.notna().sum() / original_non_missing
                )

                if conversion_ratio >= 0.8:
                    df[col] = converted

    # Remove identifier columns, but retain the target.
    columns_to_drop = [
        col for col in IDENTIFIER_COLUMNS
        if col in df.columns and col != target_col
    ]

    df = df.drop(columns=columns_to_drop)

    if target_col is not None:
        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found in dataset."
            )

        df = df.dropna(subset=[target_col])

    return df


def validate_datasets(baseline_df, production_df, target_col):
    """Validate baseline and production dataset compatibility."""

    if target_col not in baseline_df.columns:
        raise ValueError(f"Missing target column: {target_col}")

    if target_col not in production_df.columns:
        raise ValueError(f"Missing production target: {target_col}")

    baseline_features = set(baseline_df.columns) - {target_col}
    production_features = set(production_df.columns) - {target_col}

    if baseline_features != production_features:
        missing = baseline_features - production_features
        extra = production_features - baseline_features

        raise ValueError(
            f"Feature mismatch. Missing: {missing}, Extra: {extra}"
        )

    production_df = production_df[baseline_df.columns]

    return production_df


def build_preprocessor(X):
    """Build preprocessing pipelines using baseline feature types."""

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False
    )


def prepare_datasets(baseline_df, production_df, target_col):
    """Fit preprocessing on baseline data and transform both datasets."""

    production_df = validate_datasets(
        baseline_df, production_df, target_col
    )

    X_baseline = baseline_df.drop(columns=[target_col]).copy()
    y_baseline = baseline_df[target_col].copy()

    X_production = production_df.drop(columns=[target_col]).copy()
    y_production = production_df[target_col].copy()

    preprocessor = build_preprocessor(X_baseline)

    X_baseline_processed = preprocessor.fit_transform(X_baseline)
    X_production_processed = preprocessor.transform(X_production)

    feature_names = preprocessor.get_feature_names_out()

    X_baseline_processed = pd.DataFrame(
        X_baseline_processed,
        columns=feature_names
    )

    X_production_processed = pd.DataFrame(
        X_production_processed,
        columns=feature_names
    )

    return (
        X_baseline_processed,
        y_baseline,
        X_production_processed,
        y_production,
        preprocessor
    )
