"""Stateless extraction of the 6 numeric spam features from raw email text."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

FEATURES: list[str] = [
    "free_rate",
    "money_rate",
    "remove_rate",
    "exclamation_rate",
    "dollar_rate",
    "capital_run_mean",
]

_WORD_RE = re.compile(r"[A-Za-z]+")
_UPPER_RUN_RE = re.compile(r"[A-Z]+")


def extract_features_from_text(text: str) -> list[float]:
    """Compute the 6 numeric features defined in the Lab 2 plan for one message."""
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be str, got {type(text).__name__}.")

    words = _WORD_RE.findall(text)
    n_words = len(words)
    if n_words > 0:
        lower_words = [w.lower() for w in words]
        free_rate = lower_words.count("free") / n_words
        money_rate = lower_words.count("money") / n_words
        remove_rate = lower_words.count("remove") / n_words
    else:
        free_rate = 0.0
        money_rate = 0.0
        remove_rate = 0.0

    n_chars = len(text)
    if n_chars > 0:
        exclamation_rate = text.count("!") / n_chars
        dollar_rate = text.count("$") / n_chars
    else:
        exclamation_rate = 0.0
        dollar_rate = 0.0

    upper_runs = _UPPER_RUN_RE.findall(text)
    if upper_runs:
        capital_run_mean = sum(len(run) for run in upper_runs) / len(upper_runs)
    else:
        capital_run_mean = 0.0

    return [
        float(free_rate),
        float(money_rate),
        float(remove_rate),
        float(exclamation_rate),
        float(dollar_rate),
        float(capital_run_mean),
    ]


class SpamFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer mapping raw email texts to the 6 numeric features."""

    def fit(self, X: Iterable[str], y=None):
        self.feature_names_out_ = list(FEATURES)
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows = [extract_features_from_text(text) for text in X]
        if not rows:
            return np.empty((0, len(FEATURES)), dtype=np.float64)
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(FEATURES, dtype=object)
