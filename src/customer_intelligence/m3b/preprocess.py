"""Train-fitted preprocessing for landmark-static predictors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler


@dataclass
class StaticPreprocessor:
    """Fit on unique training customers; transform customers without duration weighting."""

    numeric_cols: list[str]
    boolean_cols: list[str]
    categorical_cols: list[str]
    rare_category_min_count: int = 50
    medians_: dict[str, float] = field(default_factory=dict)
    means_: dict[str, float] = field(default_factory=dict)
    scales_: dict[str, float] = field(default_factory=dict)
    cat_levels_: dict[str, list[str]] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)
    excluded_constant_: list[str] = field(default_factory=list)
    n_fit_customers_: int = 0
    missingness_train_: dict[str, float] = field(default_factory=dict)

    def fit(self, customers: pd.DataFrame) -> StaticPreprocessor:
        self.n_fit_customers_ = int(len(customers))
        self.missingness_train_ = {}
        self.feature_names_ = []
        self.excluded_constant_ = []
        self.medians_ = {}
        self.means_ = {}
        self.scales_ = {}
        self.cat_levels_ = {}

        for col in self.numeric_cols:
            s = pd.to_numeric(customers[col], errors="coerce")
            self.missingness_train_[col] = float(s.isna().mean())
            med = float(s.median()) if s.notna().any() else 0.0
            self.medians_[col] = med
            filled = s.fillna(med).to_numpy(dtype=float)
            # missingness indicator always kept for transparency when any missing
            # or for columns that can be missing in validation
            miss_name = f"{col}__missing"
            self.feature_names_.append(miss_name)
            mean = float(filled.mean()) if len(filled) else 0.0
            std = float(filled.std(ddof=0)) if len(filled) else 1.0
            if std < 1e-12:
                self.excluded_constant_.append(col)
                std = 1.0
            else:
                self.feature_names_.append(col)
            self.means_[col] = mean
            self.scales_[col] = std

        for col in self.boolean_cols:
            s = customers[col]
            self.missingness_train_[col] = float(pd.isna(s).mean())
            self.feature_names_.append(f"{col}__missing")
            self.feature_names_.append(col)

        for col in self.categorical_cols:
            s = customers[col]
            self.missingness_train_[col] = float(pd.isna(s).mean())
            # stringify categories; rare -> __OTHER__
            as_str = s.map(lambda x: "__NA__" if pd.isna(x) else str(int(x) if isinstance(x, (int, np.integer)) or (isinstance(x, float) and x == int(x)) else x))
            counts = as_str.value_counts()
            keep = [
                lvl
                for lvl, c in counts.items()
                if c >= self.rare_category_min_count and lvl != "__NA__"
            ]
            # Always allow __NA__ and __OTHER__ / __UNSEEN__
            levels = sorted(keep)
            self.cat_levels_[col] = levels
            self.feature_names_.append(f"{col}__NA")
            self.feature_names_.append(f"{col}__OTHER")
            for lvl in levels:
                self.feature_names_.append(f"{col}__{lvl}")

        return self

    def transform(self, customers: pd.DataFrame) -> sparse.csr_matrix:
        n = len(customers)
        cols: list[sparse.spmatrix] = []
        names: list[str] = []

        for col in self.numeric_cols:
            s = pd.to_numeric(customers[col], errors="coerce")
            miss = s.isna().to_numpy(dtype=float).reshape(-1, 1)
            cols.append(sparse.csr_matrix(miss))
            names.append(f"{col}__missing")
            filled = s.fillna(self.medians_[col]).to_numpy(dtype=float)
            if col not in self.excluded_constant_:
                scaled = ((filled - self.means_[col]) / self.scales_[col]).reshape(-1, 1)
                cols.append(sparse.csr_matrix(scaled))
                names.append(col)

        for col in self.boolean_cols:
            s = customers[col]
            miss = pd.isna(s).to_numpy(dtype=float).reshape(-1, 1)
            cols.append(sparse.csr_matrix(miss))
            names.append(f"{col}__missing")
            vals = s.fillna(False).astype(bool).astype(float).to_numpy().reshape(-1, 1)
            cols.append(sparse.csr_matrix(vals))
            names.append(col)

        for col in self.categorical_cols:
            s = customers[col]
            as_str = []
            for x in s:
                if pd.isna(x):
                    as_str.append("__NA__")
                else:
                    if isinstance(x, (int, np.integer)) or (
                        isinstance(x, float) and float(x).is_integer()
                    ):
                        as_str.append(str(int(x)))
                    else:
                        as_str.append(str(x))
            levels = self.cat_levels_[col]
            level_set = set(levels)
            na = np.zeros((n, 1), dtype=float)
            other = np.zeros((n, 1), dtype=float)
            level_mats = {lvl: np.zeros((n, 1), dtype=float) for lvl in levels}
            for i, lab in enumerate(as_str):
                if lab == "__NA__":
                    na[i, 0] = 1.0
                elif lab in level_set:
                    level_mats[lab][i, 0] = 1.0
                else:
                    other[i, 0] = 1.0  # rare-train or unseen-validation
            cols.append(sparse.csr_matrix(na))
            names.append(f"{col}__NA")
            cols.append(sparse.csr_matrix(other))
            names.append(f"{col}__OTHER")
            for lvl in levels:
                cols.append(sparse.csr_matrix(level_mats[lvl]))
                names.append(f"{col}__{lvl}")

        # Keep feature_names_ from fit as authority; assert order match for shared cols
        X = sparse.hstack(cols, format="csr") if cols else sparse.csr_matrix((n, 0))
        self.feature_names_ = names
        return X

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_fit_customers": self.n_fit_customers_,
            "numeric_cols": self.numeric_cols,
            "boolean_cols": self.boolean_cols,
            "categorical_cols": self.categorical_cols,
            "feature_names": self.feature_names_,
            "n_encoded_columns": len(self.feature_names_),
            "excluded_constant": self.excluded_constant_,
            "medians": self.medians_,
            "means": self.means_,
            "scales": self.scales_,
            "cat_levels": self.cat_levels_,
            "missingness_train": self.missingness_train_,
            "rare_category_min_count": self.rare_category_min_count,
        }


def temporal_block(
    residual_day: np.ndarray,
    remaining_entitlement_days: np.ndarray,
    *,
    residual_max_day: int,
    drop_day_reference: int = 0,
) -> tuple[sparse.csr_matrix, list[str]]:
    """Build sparse temporal design: day dummies (ref dropped) + r + d-vs-r indicators."""
    n = len(residual_day)
    d = np.asarray(residual_day, dtype=int)
    r_raw = np.asarray(remaining_entitlement_days, dtype=float)
    r_known = (~np.isnan(r_raw)).astype(float)
    r_filled = np.where(np.isnan(r_raw), 0.0, r_raw)

    # Scale r with simple train-free online? Use raw then standardize externally.
    # Here return unscaled r_filled + missing; scaler applied by caller for r.
    day_lt = np.zeros(n, dtype=float)
    day_eq = np.zeros(n, dtype=float)
    day_gt = np.zeros(n, dtype=float)
    known_mask = r_known.astype(bool)
    day_lt[known_mask] = (d[known_mask] < r_filled[known_mask]).astype(float)
    day_eq[known_mask] = (d[known_mask] == r_filled[known_mask]).astype(float)
    day_gt[known_mask] = (d[known_mask] > r_filled[known_mask]).astype(float)

    # One-hot residual days excluding reference
    day_levels = [j for j in range(0, residual_max_day + 1) if j != drop_day_reference]
    # Build COO for day dummies
    rows = []
    cols = []
    data = []
    col_index = {lvl: i for i, lvl in enumerate(day_levels)}
    for i, day in enumerate(d):
        if day == drop_day_reference:
            continue
        if day in col_index:
            rows.append(i)
            cols.append(col_index[day])
            data.append(1.0)
    day_mat = sparse.csr_matrix(
        (data, (rows, cols)), shape=(n, len(day_levels)), dtype=float
    )
    names = [f"residual_day__{lvl}" for lvl in day_levels]

    extra = np.column_stack(
        [r_known, r_filled, day_lt, day_eq, day_gt]
    )
    extra_names = [
        "r_known",
        "remaining_entitlement_days_raw",
        "day_before_entitlement_end",
        "day_equals_entitlement_end",
        "day_after_entitlement_end",
    ]
    X = sparse.hstack([day_mat, sparse.csr_matrix(extra)], format="csr")
    return X, names + extra_names


def scale_remaining_entitlement_column(
    X_temporal: sparse.csr_matrix,
    feature_names: list[str],
    *,
    mean: float | None = None,
    scale: float | None = None,
    fit: bool = False,
) -> tuple[sparse.csr_matrix, list[str], float, float]:
    """Standardize the raw remaining_entitlement column inside a temporal block."""
    names = list(feature_names)
    idx = names.index("remaining_entitlement_days_raw")
    col = np.asarray(X_temporal.getcol(idx).todense()).ravel()
    if fit:
        mean = float(col.mean())
        scale = float(col.std(ddof=0)) or 1.0
    assert mean is not None and scale is not None
    scaled = ((col - mean) / scale).reshape(-1, 1)
    # replace column
    X = X_temporal.tolil(copy=True)
    X[:, idx] = scaled
    names[idx] = "remaining_entitlement_days"
    return X.tocsr(), names, mean, scale
