"""Train-only Ridge preprocessing for M4.C1 D1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TERNARY_FEATURES,
)


@dataclass
class RidgePreprocessor:
    """Median impute + missingness + standardize + full one-hot (no reference drop)."""

    numeric_cols: list[str] = field(default_factory=lambda: list(NUMERIC_FEATURES))
    boolean_cols: list[str] = field(default_factory=lambda: list(BOOLEAN_FEATURES))
    categorical_cols: list[str] = field(default_factory=lambda: list(CATEGORICAL_FEATURES))
    # Ternary derived indicators except observable_plan_is_30 (dropped for Ridge).
    ternary_cols: list[str] = field(
        default_factory=lambda: [c for c in TERNARY_FEATURES if c != "observable_plan_is_30"]
    )
    medians_: dict[str, float] = field(default_factory=dict)
    means_: dict[str, float] = field(default_factory=dict)
    scales_: dict[str, float] = field(default_factory=dict)
    cat_levels_: dict[str, list[str]] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)
    excluded_constant_numeric_: list[str] = field(default_factory=list)
    n_fit_: int = 0
    dropped_structural_redundant_: list[str] = field(
        default_factory=lambda: ["observable_plan_is_30"]
    )
    unseen_counts_: dict[str, int] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> RidgePreprocessor:
        self.n_fit_ = int(len(df))
        self.feature_names_ = []
        self.excluded_constant_numeric_ = []
        self.medians_ = {}
        self.means_ = {}
        self.scales_ = {}
        self.cat_levels_ = {}

        for col in self.numeric_cols:
            s = pd.to_numeric(df[col], errors="coerce")
            med = float(s.median()) if s.notna().any() else 0.0
            self.medians_[col] = med
            filled = s.fillna(med).to_numpy(dtype=float)
            self.feature_names_.append(f"{col}__missing")
            mean = float(filled.mean()) if len(filled) else 0.0
            std = float(filled.std(ddof=0)) if len(filled) else 1.0
            if std < 1e-12:
                self.excluded_constant_numeric_.append(col)
                std = 1.0
            else:
                self.feature_names_.append(col)
            self.means_[col] = mean
            self.scales_[col] = std

        for col in self.boolean_cols:
            self.feature_names_.append(f"{col}__missing")
            self.feature_names_.append(col)

        for col in self.ternary_cols:
            # Treat as categorical with levels 0, 1, and NA — full one-hot.
            levels = ["0", "1"]
            self.cat_levels_[col] = levels
            self.feature_names_.append(f"{col}__NA")
            self.feature_names_.append(f"{col}__UNSEEN")
            for lvl in levels:
                self.feature_names_.append(f"{col}__{lvl}")

        for col in self.categorical_cols:
            s = df[col]
            labels = [_cat_label(x) for x in s]
            # Keep all non-NA training levels (no rare pooling — preserve M4 distinctions).
            keep = sorted({lab for lab in labels if lab != "__NA__"})
            self.cat_levels_[col] = keep
            self.feature_names_.append(f"{col}__NA")
            self.feature_names_.append(f"{col}__UNSEEN")
            for lvl in keep:
                self.feature_names_.append(f"{col}__{lvl}")

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        blocks: list[np.ndarray] = []
        names: list[str] = []
        self.unseen_counts_ = {}

        for col in self.numeric_cols:
            s = pd.to_numeric(df[col], errors="coerce")
            miss = s.isna().to_numpy(dtype=float)
            blocks.append(miss.reshape(-1, 1))
            names.append(f"{col}__missing")
            filled = s.fillna(self.medians_[col]).to_numpy(dtype=float)
            if col not in self.excluded_constant_numeric_:
                scaled = ((filled - self.means_[col]) / self.scales_[col]).reshape(-1, 1)
                blocks.append(scaled)
                names.append(col)

        for col in self.boolean_cols:
            s = df[col]
            miss = pd.isna(s).to_numpy(dtype=float)
            blocks.append(miss.reshape(-1, 1))
            names.append(f"{col}__missing")
            vals = s.fillna(False).astype(bool).astype(float).to_numpy().reshape(-1, 1)
            blocks.append(vals)
            names.append(col)

        for col in self.ternary_cols + self.categorical_cols:
            if col in self.ternary_cols:
                raw = pd.to_numeric(df[col], errors="coerce")
                labels = []
                for x in raw:
                    if pd.isna(x):
                        labels.append("__NA__")
                    else:
                        labels.append(str(int(x)))
            else:
                labels = [_cat_label(x) for x in df[col]]
            levels = self.cat_levels_[col]
            level_set = set(levels)
            na = np.zeros((n, 1), dtype=float)
            unseen = np.zeros((n, 1), dtype=float)
            mats = {lvl: np.zeros((n, 1), dtype=float) for lvl in levels}
            n_unseen = 0
            for i, lab in enumerate(labels):
                if lab == "__NA__":
                    na[i, 0] = 1.0
                elif lab in level_set:
                    mats[lab][i, 0] = 1.0
                else:
                    unseen[i, 0] = 1.0
                    n_unseen += 1
            self.unseen_counts_[col] = n_unseen
            blocks.append(na)
            names.append(f"{col}__NA")
            blocks.append(unseen)
            names.append(f"{col}__UNSEEN")
            for lvl in levels:
                blocks.append(mats[lvl])
                names.append(f"{col}__{lvl}")

        X = np.hstack(blocks) if blocks else np.zeros((n, 0), dtype=float)
        if names != self.feature_names_:
            # Prefer fit-time names; transform must match.
            raise RuntimeError("Ridge feature name order mismatch between fit and transform")
        return X

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_fit": self.n_fit_,
            "n_features": len(self.feature_names_),
            "feature_names": list(self.feature_names_),
            "excluded_constant_numeric": list(self.excluded_constant_numeric_),
            "dropped_structural_redundant": list(self.dropped_structural_redundant_),
            "medians": self.medians_,
            "means": self.means_,
            "scales": self.scales_,
            "cat_levels": self.cat_levels_,
            "unseen_counts_last_transform": dict(self.unseen_counts_),
        }


def _cat_label(x: Any) -> str:
    if pd.isna(x):
        return "__NA__"
    if isinstance(x, (bool, np.bool_)):
        return "1" if bool(x) else "0"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float) and float(x).is_integer():
        return str(int(x))
    return str(x)
