"""Training design integrity for selected M3.B models."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from customer_intelligence.m3b.design import LandmarkDesignFactory


def restore_factory(blob: dict[str, Any]) -> LandmarkDesignFactory:
    fs = blob["factory_state"]
    return LandmarkDesignFactory(
        residual_max_day=int(fs["residual_max_day"]),
        landmark_days=int(fs["landmark_days"]),
        numeric_cols=list(fs["numeric_cols"]),
        boolean_cols=list(fs["boolean_cols"]),
        categorical_cols=list(fs["categorical_cols"]),
        full_additional_cols=list(fs["full_additional_cols"]),
        drop_day_reference=int(fs["drop_day_reference"]),
        preprocessor=fs["preprocessor"],
        r_mean_=float(fs["r_mean"]),
        r_scale_=float(fs["r_scale"]),
    )


def load_train_customers(customers_path, landmark: int) -> pd.DataFrame:
    cust = pd.read_parquet(customers_path)
    return cust.loc[
        (cust["temporal_partition"] == "initial_train")
        & (cust["landmark_days"] == int(landmark))
        & (cust["survival_risk_set_eligible"])
        & (cust["outcome_usable"])
    ].copy()


def column_stats(X: sparse.spmatrix, names: list[str], focus: list[str] | None = None) -> dict[str, Any]:
    X = sparse.csr_matrix(X)
    out = {}
    targets = focus if focus is not None else names
    name_to_idx = {n: i for i, n in enumerate(names)}
    for name in targets:
        if name not in name_to_idx:
            out[name] = {"present": False}
            continue
        j = name_to_idx[name]
        col = np.asarray(X.getcol(j).todense()).ravel()
        out[name] = {
            "present": True,
            "index": j,
            "min": float(col.min()),
            "max": float(col.max()),
            "mean": float(col.mean()),
            "std": float(col.std(ddof=0)),
            "n_distinct": int(len(np.unique(col))),
            "nnz": int(np.count_nonzero(col)),
            "is_constant": bool(col.min() == col.max()),
            "is_all_zero": bool(np.all(col == 0)),
            "is_all_one": bool(np.all(col == 1)),
        }
    return out


def audit_design(blob: dict[str, Any], train_customers: pd.DataFrame) -> dict[str, Any]:
    spec = blob["spec"]
    factory = restore_factory(blob)
    design = factory.build_training(train_customers, spec=spec)
    X = design.X
    y = design.y
    names = list(design.feature_names)
    saved_names = list(blob["feature_names"])
    model = blob["model"]

    focus = [
        "r_known",
        "remaining_entitlement_days",
        "day_before_entitlement_end",
        "day_equals_entitlement_end",
        "day_after_entitlement_end",
        "residual_day__1",
        "residual_day__30",
        f"residual_day__{factory.residual_max_day}",
    ]
    # include residual day 0 reference presence check
    stats = column_stats(X, names, focus=[c for c in focus if c in names or c.startswith("residual")])
    # all residual-day columns summary
    day_cols = [n for n in names if n.startswith("residual_day__")]
    day_nnz = []
    for n in day_cols:
        j = names.index(n)
        day_nnz.append(int(X.getcol(j).nnz))

    # Linear dependency checks on entitlement indicators
    idx = {n: names.index(n) for n in [
        "r_known",
        "day_before_entitlement_end",
        "day_equals_entitlement_end",
        "day_after_entitlement_end",
    ] if n in names}
    r_known = np.asarray(X.getcol(idx["r_known"]).todense()).ravel()
    before = np.asarray(X.getcol(idx["day_before_entitlement_end"]).todense()).ravel()
    equals = np.asarray(X.getcol(idx["day_equals_entitlement_end"]).todense()).ravel()
    after = np.asarray(X.getcol(idx["day_after_entitlement_end"]).todense()).ravel()
    sum_ind = before + equals + after
    dep_ok = bool(np.allclose(sum_ind, r_known))
    r_all_one = bool(np.allclose(r_known, 1.0))

    # Constant / all-zero columns
    constants = []
    all_zero = []
    for j, n in enumerate(names):
        col = X.getcol(j)
        if col.nnz == 0:
            all_zero.append(n)
            constants.append(n)
            continue
        data = col.data
        # sparse zeros elsewhere; check if all stored values equal and nnz==n
        if col.nnz == X.shape[0] and np.allclose(data, data[0]):
            constants.append(n)
        elif col.nnz < X.shape[0] and np.allclose(data, 0):
            all_zero.append(n)

    # Duplicate columns (exact): compare a few high-risk ones only via hash of data
    # Full pairwise too expensive; check entitlement + sample residual days
    duplicates = []
    check_idxs = list(idx.values()) + [names.index(n) for n in day_cols[:5] + day_cols[-3:]]
    check_idxs = sorted(set(check_idxs))
    for a_i, ai in enumerate(check_idxs):
        ca = X.getcol(ai)
        for bi in check_idxs[a_i + 1 :]:
            cb = X.getcol(bi)
            if ca.nnz == cb.nnz and np.array_equal(ca.indices, cb.indices) and np.array_equal(ca.data, cb.data):
                duplicates.append([names[ai], names[bi]])

    coef = np.asarray(model.coef_, dtype=float).ravel()
    coef_map_ok = len(coef) == len(names) == len(saved_names) and names == saved_names

    return {
        "spec": spec,
        "landmark_days": int(factory.landmark_days),
        "n_train_customers": int(len(train_customers)),
        "matrix_shape": [int(X.shape[0]), int(X.shape[1])],
        "matrix_format": type(X).__name__,
        "dtype": str(X.dtype),
        "nnz": int(X.nnz),
        "density": float(X.nnz) / float(X.shape[0] * X.shape[1]),
        "n_events": int(np.sum(y)),
        "feature_names_match_saved": names == saved_names,
        "coef_index_alignment_ok": coef_map_ok,
        "n_features": len(names),
        "estimator": {
            "class": type(model).__name__,
            "solver": getattr(model, "solver", None),
            "fit_intercept": bool(model.fit_intercept),
            "penalty": getattr(model, "penalty", "l2"),
            "C": float(model.C),
            "tol": float(model.tol),
            "max_iter": int(model.max_iter),
            "n_iter_": (
                int(np.max(model.n_iter_))
                if hasattr(model, "n_iter_") and np.ndim(model.n_iter_)
                else (int(model.n_iter_) if hasattr(model, "n_iter_") else None)
            ),
            "warm_start": bool(getattr(model, "warm_start", False)),
            "intercept_": float(model.intercept_[0]),
            "note": "Persisted objects are coefficient snapshots cloned after each C; n_iter_ may be absent.",
        },
        "column_stats": stats,
        "residual_day_dummy_count": len(day_cols),
        "residual_day_reference_dropped": factory.drop_day_reference,
        "residual_day_nnz_min": int(min(day_nnz)) if day_nnz else None,
        "residual_day_nnz_max": int(max(day_nnz)) if day_nnz else None,
        "r_known_all_ones": r_all_one,
        "before_plus_equals_plus_after_equals_r_known": dep_ok,
        "max_abs_dep_residual": float(np.max(np.abs(sum_ind - r_known))),
        "constant_columns": constants,
        "all_zero_columns": all_zero,
        "duplicate_column_pairs_checked": duplicates,
        "coef_r_known": float(coef[names.index("r_known")]),
        "coef_before": float(coef[names.index("day_before_entitlement_end")]),
        "coef_equals": float(coef[names.index("day_equals_entitlement_end")]),
        "coef_after": float(coef[names.index("day_after_entitlement_end")]),
        "sum_entitlement_indicator_coefs": float(
            coef[names.index("day_before_entitlement_end")]
            + coef[names.index("day_equals_entitlement_end")]
            + coef[names.index("day_after_entitlement_end")]
        ),
        "design": design,
        "factory": factory,
        "X": X,
        "y": y,
        "feature_names": names,
    }
