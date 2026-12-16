"""Train-only categorical encoding for HistGradientBoosting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    GB_PREDICTOR_NAMES,
    NUMERIC_FEATURES,
    TERNARY_FEATURES,
    TERNARY_FEATURES_H150,
)


@dataclass
class GBPreprocessor:
    """Map categoricals / booleans / ternaries to integer codes; keep numeric NaN."""

    numeric_cols: list[str] = field(default_factory=lambda: list(NUMERIC_FEATURES))
    categorical_cols: list[str] = field(
        default_factory=lambda: list(CATEGORICAL_FEATURES) + list(BOOLEAN_FEATURES) + list(TERNARY_FEATURES)
    )
    predictor_names: list[str] | None = None
    # Codes: 0 = NA/missing, 1..K = train levels, K+1 = unseen
    vocab_: dict[str, dict[str, int]] = field(default_factory=dict)
    n_categories_: dict[str, int] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)
    categorical_feature_indices_: list[int] = field(default_factory=list)
    n_fit_: int = 0
    unseen_counts_: dict[str, int] = field(default_factory=dict)
    max_bins: int = 255

    def fit(self, df: pd.DataFrame) -> GBPreprocessor:
        self.n_fit_ = int(len(df))
        self.vocab_ = {}
        self.n_categories_ = {}
        self.feature_names_ = list(self.predictor_names or GB_PREDICTOR_NAMES)
        self.categorical_feature_indices_ = []

        name_to_idx = {n: i for i, n in enumerate(self.feature_names_)}
        for col in self.categorical_cols:
            if col not in name_to_idx:
                continue
            labels = [_label(col, x) for x in df[col]]
            levels = sorted({lab for lab in labels if lab != "__NA__"})
            # code 0 reserved for NA; 1..len(levels) for known; len+1 unseen
            mapping = {lab: i + 1 for i, lab in enumerate(levels)}
            self.vocab_[col] = mapping
            # Number of categories passed to HGB includes NA and unseen slots
            n_cats = len(levels) + 2  # NA + levels + unseen
            if n_cats > self.max_bins:
                raise RuntimeError(
                    f"Categorical {col} needs {n_cats} bins > max_bins={self.max_bins}"
                )
            self.n_categories_[col] = n_cats
            self.categorical_feature_indices_.append(name_to_idx[col])
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
        n = len(df)
        X = np.zeros((n, len(self.feature_names_)), dtype=float)
        unseen: dict[str, int] = {}
        name_to_idx = {n: i for i, n in enumerate(self.feature_names_)}

        for col in self.numeric_cols:
            X[:, name_to_idx[col]] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

        for col in self.categorical_cols:
            if col not in name_to_idx:
                continue
            mapping = self.vocab_[col]
            unseen_code = len(mapping) + 1
            codes = np.zeros(n, dtype=float)
            n_unseen = 0
            for i, x in enumerate(df[col]):
                lab = _label(col, x)
                if lab == "__NA__":
                    codes[i] = 0.0
                elif lab in mapping:
                    codes[i] = float(mapping[lab])
                else:
                    codes[i] = float(unseen_code)
                    n_unseen += 1
            unseen[col] = n_unseen
            X[:, name_to_idx[col]] = codes

        self.unseen_counts_ = unseen
        return X, unseen

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_fit": self.n_fit_,
            "feature_names": list(self.feature_names_),
            "categorical_feature_indices": list(self.categorical_feature_indices_),
            "n_categories": dict(self.n_categories_),
            "vocab": {k: dict(v) for k, v in self.vocab_.items()},
            "unseen_counts_last_transform": dict(self.unseen_counts_),
            "max_bins": self.max_bins,
        }


def _label(col: str, x: Any) -> str:
    if pd.isna(x):
        return "__NA__"
    if col in BOOLEAN_FEATURES:
        return "1" if bool(x) else "0"
    if col in TERNARY_FEATURES or col in TERNARY_FEATURES_H150:
        return str(int(float(x)))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float) and float(x).is_integer():
        return str(int(x))
    return str(x)
