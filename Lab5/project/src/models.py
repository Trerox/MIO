"""Preprocessing transformers and candidate model factories for digit classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class PixelIntensityScaler(BaseEstimator, TransformerMixin):
    """Scale raw 8-bit grayscale pixel intensities [0, 255] linearly into [0, 1].

    Unlike StandardScaler, this preserves the shared physical intensity scale
    across all 64 pixels and avoids amplifying rare non-zero border pixels.
    """

    def __init__(self, max_value: float = 255.0) -> None:
        self.max_value = max_value

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "PixelIntensityScaler":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return arr / float(self.max_value)


def make_scaler(scaler_name: str) -> BaseEstimator:
    """Create a named preprocessing scaler."""
    if scaler_name == "intensity":
        return PixelIntensityScaler(max_value=255.0)
    if scaler_name == "standard":
        return StandardScaler()
    raise ValueError(f"Unknown scaler: {scaler_name}")


def build_pipeline(
    model_family: str,
    scaler_name: str = "intensity",
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Build a scikit-learn Pipeline (scaler + classifier) from explicit config."""
    cfg = dict(params or {})
    scaler = make_scaler(scaler_name)

    if model_family == "logreg":
        clf = LogisticRegression(
            C=float(cfg.get("C", 1.0)),
            max_iter=int(cfg.get("max_iter", 2000)),
            random_state=random_state,
        )
    elif model_family == "svm_rbf":
        clf = SVC(
            kernel="rbf",
            C=float(cfg.get("C", 3.0)),
            gamma=cfg.get("gamma", "scale"),
            random_state=random_state,
        )
    elif model_family == "knn":
        clf = KNeighborsClassifier(
            n_neighbors=int(cfg.get("n_neighbors", 5)),
            weights=str(cfg.get("weights", "distance")),
            metric=str(cfg.get("metric", "euclidean")),
        )
    else:
        raise ValueError(f"Unknown model_family: {model_family}")

    return Pipeline([("scaler", scaler), ("classifier", clf)])
