
import os
import joblib
import numpy as np


class ModelAdapter:
    """
    Unified interface for supported scikit-learn-style
    classification models.
    """

    def __init__(self, model):
        if model is None:
            raise ValueError("A valid model must be provided.")

        if not hasattr(model, "predict"):
            raise ValueError(
                "The supplied model must implement predict()."
            )

        self.model = model

    @classmethod
    def load_model(cls, model_path):
        """Load a serialized model and wrap it."""

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        model = joblib.load(model_path)

        return cls(model)

    def predict(self, X):
        """Generate class predictions."""

        predictions = np.asarray(self.model.predict(X))

        if predictions.ndim != 1:
            raise ValueError(
                "Model predictions must be one-dimensional."
            )

        return predictions

    def predict_proba(self, X):
        """
        Generate class probabilities.

        Raises an error if the model does not support
        probability predictions.
        """

        if not hasattr(self.model, "predict_proba"):
            raise NotImplementedError(
                "This model does not support predict_proba()."
            )

        probabilities = np.asarray(
            self.model.predict_proba(X),
            dtype=float
        )

        if probabilities.ndim != 2:
            raise ValueError(
                "Probability predictions must be two-dimensional."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Model returned invalid probability values."
            )

        if (probabilities < 0).any():
            raise ValueError(
                "Probabilities cannot be negative."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5
        ):
            raise ValueError(
                "Probability rows must sum to 1."
            )

        return probabilities

    def decision_function(self, X):
        """Retrieve decision scores when supported."""

        if not hasattr(self.model, "decision_function"):
            raise NotImplementedError(
                "This model does not support decision_function()."
            )

        return np.asarray(
            self.model.decision_function(X)
        )

    def get_metadata(self):
        """Return model information and supported capabilities."""

        model_name = type(self.model).__name__

        classes = getattr(self.model, "classes_", None)

        if classes is not None:
            classes = [
                str(value) for value in classes
            ]

        feature_count = getattr(
            self.model,
            "n_features_in_",
            None
        )

        feature_names = getattr(
            self.model,
            "feature_names_in_",
            None
        )

        return {
            "model_type": model_name,
            "model_module": type(self.model).__module__,
            "number_of_features": (
                int(feature_count)
                if feature_count is not None else None
            ),
            "feature_names": (
                [str(name) for name in feature_names]
                if feature_names is not None else None
            ),
            "classes": classes,
            "capabilities": {
                "predict": True,
                "predict_proba": hasattr(
                    self.model, "predict_proba"
                ),
                "decision_function": hasattr(
                    self.model, "decision_function"
                )
            }
        }
