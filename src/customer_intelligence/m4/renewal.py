"""Structured renewal schedule, S1 predictions, and oracle decompositions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def residual_max_day(landmark: int) -> int:
    return 150 - int(landmark)


def renewal_opportunities(r: int, D: int) -> list[int]:
    """d_k = r + 30*k for k>=0 with 0 <= d_k <= D."""
    if r > D:
        return []
    out = []
    k = 0
    while True:
        d = r + 30 * k
        if d > D:
            break
        if d >= 0:
            out.append(d)
        k += 1
    return out


def expected_count_from_survival(S_row: np.ndarray, opps: list[int]) -> float:
    if not opps:
        return 0.0
    return float(sum(float(S_row[d]) for d in opps))


def oracle_count_from_U(U: float | None, survived_beyond_D: bool, opps: list[int], D: int) -> int:
    """K_oracle = sum 1[U > d_k]. Event-free through H150 => all opportunities count."""
    if not opps:
        return 0
    if survived_beyond_D:
        return len(opps)
    if U is None or not np.isfinite(U):
        raise RuntimeError("Incomplete survival label for oracle")
    u = float(U)
    return int(sum(1 for d in opps if u > d))


def build_schedule_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        L = int(row["landmark_days"])
        D = residual_max_day(L)
        r = int(row["remaining_entitlement_days"])
        opps = renewal_opportunities(r, D)
        rows.append(
            {
                "msno": row["msno"],
                "landmark_days": L,
                "r": r,
                "D": D,
                "n_opportunities": len(opps),
                "first_opportunity": opps[0] if opps else None,
                "last_opportunity": opps[-1] if opps else None,
                "opportunities": opps,
                "p": float(row["last_eligible_payment_amount_ntd"]),
                "expire_at_landmark": r == 0,
            }
        )
    return pd.DataFrame(rows)


def s1_predict(
    schedule: pd.DataFrame,
    S: np.ndarray | None,
    *,
    km_curve: np.ndarray | None = None,
    model_id: str,
) -> pd.DataFrame:
    """Compute Y_hat = p * sum S(d_k). S is per-customer rows aligned to schedule order,
    or km_curve is a shared unconditional curve."""
    n_hat = np.zeros(len(schedule), dtype=float)
    for i, row in schedule.reset_index(drop=True).iterrows():
        opps = row["opportunities"]
        if isinstance(opps, float) and np.isnan(opps):
            opps = []
        if km_curve is not None:
            srow = km_curve
        else:
            assert S is not None
            srow = S[i]
        n_hat[i] = expected_count_from_survival(srow, list(opps))
    p = schedule["p"].to_numpy(dtype=float)
    out = schedule[["msno", "landmark_days", "p", "n_opportunities", "r", "expire_at_landmark"]].copy()
    out["model_id"] = model_id
    out["N_hat"] = n_hat
    out["prediction_raw"] = p * n_hat
    out["prediction_scored"] = out["prediction_raw"]
    return out


def attach_survival_labels(
    structured_val: pd.DataFrame,
    survival_customers_path: str,
) -> pd.DataFrame:
    """Join M3.A residual survival labels for oracle construction."""
    sc = pd.read_parquet(survival_customers_path)
    sc["msno"] = sc["msno"].astype(str)
    cols = [
        "msno",
        "landmark_days",
        "outcome_usable",
        "event_indicator",
        "residual_duration_days",
        "outcome_class",
        "followup_complete_h150",
    ]
    m = structured_val.copy()
    m["msno"] = m["msno"].astype(str)
    out = m.merge(sc[cols], on=["msno", "landmark_days"], how="left", validate="one_to_one")
    if out["outcome_usable"].isna().any():
        raise RuntimeError("Missing survival labels for structured customers")
    return out


def compute_oracles(labeled: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    sched = schedule.merge(
        labeled[
            [
                "msno",
                "landmark_days",
                "event_indicator",
                "residual_duration_days",
                "outcome_class",
                "outcome_usable",
                "followup_complete_h150",
                "y_early",
                "n_early",
            ]
        ],
        on=["msno", "landmark_days"],
        how="left",
    )
    if not bool(sched["outcome_usable"].all()):
        n_bad = int((~sched["outcome_usable"].astype(bool)).sum())
        raise RuntimeError(f"Unexpected unusable survival labels in structured S: {n_bad}")
    if not bool(sched["followup_complete_h150"].all()):
        raise RuntimeError("Unexpected incomplete H150 follow-up in structured S")

    K = []
    for _, row in sched.iterrows():
        opps = list(row["opportunities"])
        D = int(row["D"])
        # Event-free through H150
        survived = (int(row["event_indicator"]) == 0) and (
            str(row["outcome_class"]) in {"event_free_h150", "event_after_h150_window"}
            or int(row["residual_duration_days"]) >= D
            and int(row["event_indicator"]) == 0
        )
        # More precise: confirmed event => U = residual_duration_days
        if int(row["event_indicator"]) == 1:
            U = float(row["residual_duration_days"])
            survived_beyond = False
        else:
            # usable event-free path through residual max
            U = None
            survived_beyond = True
        K.append(oracle_count_from_U(U, survived_beyond, opps, D))
    sched["K_oracle"] = np.asarray(K, dtype=int)
    sched["Y_oracle_survival"] = sched["p"] * sched["K_oracle"]
    sched["Y_oracle_count"] = sched["p"] * sched["n_early"].astype(float)
    return sched


def three_component_errors(
    N_hat: np.ndarray,
    K_oracle: np.ndarray,
    N_early: np.ndarray,
    p: np.ndarray,
    Y_early: np.ndarray,
) -> dict[str, Any]:
    e_surv = p * (N_hat - K_oracle)
    e_sched = p * (K_oracle - N_early)
    e_amt = p * N_early - Y_early
    e_tot = p * N_hat - Y_early
    e_econ = e_sched + e_amt
    assert np.allclose(e_tot, e_surv + e_sched + e_amt, atol=1e-8)
    assert np.allclose(e_tot, e_surv + e_econ, atol=1e-8)

    def mag(e: np.ndarray) -> dict[str, float]:
        return {
            "mean_signed": float(np.mean(e)),
            "mae": float(np.mean(np.abs(e))),
            "rmse": float(np.sqrt(np.mean(e**2))),
            "mse": float(np.mean(e**2)),
        }

    mse_tot = float(np.mean(e_tot**2))
    cross = {
        "2mean_surv_sched": float(2 * np.mean(e_surv * e_sched)),
        "2mean_surv_amt": float(2 * np.mean(e_surv * e_amt)),
        "2mean_sched_amt": float(2 * np.mean(e_sched * e_amt)),
    }
    recon = (
        float(np.mean(e_surv**2))
        + float(np.mean(e_sched**2))
        + float(np.mean(e_amt**2))
        + cross["2mean_surv_sched"]
        + cross["2mean_surv_amt"]
        + cross["2mean_sched_amt"]
    )
    return {
        "e_survival": mag(e_surv),
        "e_schedule": mag(e_sched),
        "e_amount": mag(e_amt),
        "e_economic": mag(e_econ),
        "e_total": mag(e_tot),
        "mean_sum_identity_ok": abs(
            float(np.mean(e_tot))
            - (float(np.mean(e_surv)) + float(np.mean(e_sched)) + float(np.mean(e_amt)))
        )
        < 1e-8,
        "mse_total": mse_tot,
        "mse_cross_terms": cross,
        "mse_reconstruction": recon,
        "mse_identity_ok": abs(mse_tot - recon) < 1e-6,
        "pointwise_arrays": {
            "e_survival": e_surv,
            "e_schedule": e_sched,
            "e_amount": e_amt,
            "e_total": e_tot,
        },
    }
