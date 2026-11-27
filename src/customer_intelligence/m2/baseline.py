"""Historical-mean remaining-payment baseline for L30/L60."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m2.config import M2Config


def _error_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    return {
        "n": int(y_true.size),
        "mean_actual_ntd": float(np.mean(y_true)),
        "mean_predicted_ntd": float(np.mean(y_pred)),
        "sum_actual_ntd": float(np.sum(y_true)),
        "sum_predicted_ntd": float(np.sum(y_pred)),
        "signed_mean_error_ntd": float(np.mean(err)),
        "mae_ntd": float(np.mean(abs_err)),
        "rmse_ntd": float(np.sqrt(np.mean(err**2))),
        "aggregate_signed_error_ntd": float(np.sum(err)),
        "aggregate_relative_error": (
            float(np.sum(err) / np.sum(y_true)) if np.sum(y_true) != 0 else None
        ),
    }


def fit_historical_mean_baseline(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> dict[str, Any]:
    """Fit train-only historical means; score validation only.

    Fit uses initial_train outcomes available at the approved initial fit date
    (monetary_label_available_at_initial_fit). Held-out is not scored.
    """
    glob = cfg.m1c_landmarks_glob
    fit_date = cfg.initial_fitting_date.isoformat()

    results: dict[str, Any] = {
        "method": "historical_mean_remaining_payments",
        "fit_partition": "initial_train",
        "fit_information_cutoff": fit_date,
        "score_partition": "validation",
        "held_out_scored": False,
        "landmarks": {},
    }

    for L in cfg.landmarks_days:
        train = con.execute(
            f"""
            SELECT remaining_payments_ntd, structured_comparator_eligible
            FROM read_parquet('{glob}')
            WHERE temporal_partition = 'initial_train'
              AND landmark_days = {int(L)}
              AND monetary_label_available_at_initial_fit
              AND remaining_payments_ntd IS NOT NULL
            """
        ).df()

        if train.empty:
            raise RuntimeError(f"No trainable rows for historical baseline at L{L}")

        mu_full = float(train["remaining_payments_ntd"].mean())
        train_struct = train.loc[train["structured_comparator_eligible"]]
        mu_struct = (
            float(train_struct["remaining_payments_ntd"].mean())
            if not train_struct.empty
            else mu_full
        )

        val = con.execute(
            f"""
            SELECT
              remaining_payments_ntd,
              structured_comparator_eligible
            FROM read_parquet('{glob}')
            WHERE temporal_partition = 'validation'
              AND landmark_days = {int(L)}
              AND monetary_label_mature
              AND remaining_payments_ntd IS NOT NULL
            """
        ).df()

        y_full = val["remaining_payments_ntd"].to_numpy(dtype=float)
        pred_full = np.full_like(y_full, mu_full, dtype=float)

        val_s = val.loc[val["structured_comparator_eligible"]]
        y_s = val_s["remaining_payments_ntd"].to_numpy(dtype=float)
        pred_s = np.full_like(y_s, mu_struct, dtype=float)

        results["landmarks"][str(L)] = {
            "fit": {
                "n_train_full": int(len(train)),
                "n_train_structured": int(len(train_struct)),
                "historical_mean_remaining_full_ntd": mu_full,
                "historical_mean_remaining_structured_ntd": mu_struct,
            },
            "validation_full_monetary": {
                "denominator": int(len(val)),
                "errors": _error_summary(y_full, pred_full),
            },
            "validation_structured_comparator": {
                "denominator": int(len(val_s)),
                "errors": _error_summary(y_s, pred_s),
                "note": (
                    "Structured subset scored with the structured-train historical mean; "
                    "same customers would be used for baseline vs direct vs structured "
                    "comparison in M4."
                ),
            },
        }

    results["reuse_for_m4"] = (
        "Persist landmark-specific historical means as the monetary baseline "
        "reference; do not treat these validation errors as final model comparison."
    )
    return results
