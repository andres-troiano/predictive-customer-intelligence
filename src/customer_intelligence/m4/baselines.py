"""M4-local historical mean baselines B0 / B0-R / B0-S."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.config import M4C1Config
from customer_intelligence.m4.data import slice_population
from customer_intelligence.m4.metrics import monetary_metrics


def fit_historical_means(df: pd.DataFrame, cfg: M4C1Config) -> dict[str, Any]:
    """Fit population-specific H180 means on initial_train availability rows."""
    out: dict[str, Any] = {
        "method": "m4_historical_mean_remaining_payments",
        "fit_partition": "initial_train",
        "score_partition": "validation",
        "landmarks": {},
        "m2_reconciliation": {},
    }
    m2_path = cfg.m2_historical_baseline
    m2 = json.loads(m2_path.read_text()) if m2_path.exists() else None

    for L in cfg.landmarks_days:
        train_f = slice_population(df, partition="initial_train", landmark=L, population="F")
        train_r = slice_population(df, partition="initial_train", landmark=L, population="R")
        train_s = slice_population(df, partition="initial_train", landmark=L, population="S")
        means = {
            "B0": float(train_f["remaining_payments_ntd"].mean()),
            "B0_R": float(train_r["remaining_payments_ntd"].mean()),
            "B0_S": float(train_s["remaining_payments_ntd"].mean()),
        }
        n_fit = {
            "B0": int(len(train_f)),
            "B0_R": int(len(train_r)),
            "B0_S": int(len(train_s)),
        }
        val_metrics: dict[str, Any] = {}
        for pop, key in [("F", "B0"), ("R", "B0_R"), ("S", "B0_S")]:
            val = slice_population(df, partition="validation", landmark=L, population=pop)
            y = val["remaining_payments_ntd"].to_numpy(dtype=float)
            pred = np.full_like(y, means[key], dtype=float)
            val_metrics[key] = monetary_metrics(
                y,
                pred,
                y_total=val["total_h180_payments_ntd"].to_numpy(dtype=float),
                observed=val["observed_payments_ntd"].to_numpy(dtype=float),
                acquisition_month=val["acquisition_month"].to_numpy(),
                baseline_mse=None,
            )
            val_metrics[key]["baseline_mse"] = float(val_metrics[key]["mse"])
            val_metrics[key]["mean_constant"] = means[key]

        out["landmarks"][str(L)] = {
            "n_fit": n_fit,
            "means": means,
            "validation": val_metrics,
        }

        if m2 is not None:
            m2L = m2["landmarks"][str(L)]
            out["m2_reconciliation"][str(L)] = {
                "B0_mean_diff": means["B0"] - float(m2L["fit"]["historical_mean_remaining_full_ntd"]),
                "B0_S_mean_diff": means["B0_S"]
                - float(m2L["fit"]["historical_mean_remaining_structured_ntd"]),
                "B0_val_mae_diff": val_metrics["B0"]["mae"]
                - float(m2L["validation_full_monetary"]["errors"]["mae_ntd"]),
                "B0_S_val_mae_diff": val_metrics["B0_S"]["mae"]
                - float(m2L["validation_structured_comparator"]["errors"]["mae_ntd"]),
                "B0_val_rmse_diff": val_metrics["B0"]["rmse"]
                - float(m2L["validation_full_monetary"]["errors"]["rmse_ntd"]),
                "B0_S_val_rmse_diff": val_metrics["B0_S"]["rmse"]
                - float(m2L["validation_structured_comparator"]["errors"]["rmse_ntd"]),
            }

    return out


def baseline_predictions(
    df_pop: pd.DataFrame,
    mean_value: float,
    *,
    model_id: str,
) -> pd.DataFrame:
    y = df_pop["remaining_payments_ntd"].to_numpy(dtype=float)
    pred = np.full(len(df_pop), float(mean_value), dtype=float)
    return pd.DataFrame(
        {
            "msno": df_pop["msno"].to_numpy(),
            "landmark_days": df_pop["landmark_days"].to_numpy(),
            "model_id": model_id,
            "prediction_raw": pred,
            "prediction_scored": pred,
            "y_remaining": y,
            "observed_payments_ntd": df_pop["observed_payments_ntd"].to_numpy(),
            "total_h180_payments_ntd": df_pop["total_h180_payments_ntd"].to_numpy(),
            "acquisition_month": df_pop["acquisition_month"].astype(str).to_numpy(),
            "in_R": df_pop["survival_risk_set_eligible"].astype(bool).to_numpy(),
            "in_S": df_pop["structured_comparator_eligible"].astype(bool).to_numpy(),
        }
    )
