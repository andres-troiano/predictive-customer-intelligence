"""Structured H150 monetary dataset construction for M4.D1."""

from __future__ import annotations

from typing import Any

import pandas as pd

from customer_intelligence.m4.config import M4C1Config
from customer_intelligence.m4.data import connect, load_development_landmarks, slice_population
from customer_intelligence.m4.features import add_derived_indicators


def build_h150_structured_frame(
    cfg: M4C1Config,
    *,
    m1a_duckdb: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return structured development rows with Y_early, N_early, Y_tail."""
    con = connect(cfg)
    landmarks = load_development_landmarks(cfg, con)
    parts = []
    for partition in cfg.analysis["development_partitions"]:
        for L in cfg.landmarks_days:
            parts.append(
                slice_population(landmarks, partition=partition, landmark=L, population="S")
            )
    base = pd.concat(parts, ignore_index=True)
    base = add_derived_indicators(base)

    # Attach landmark_date / acquisition_date from M1.C (authoritative calendar fields).
    glob = cfg.m1c_landmarks_glob
    meta = con.execute(
        f"""
        SELECT
          CAST(msno AS VARCHAR) AS msno,
          landmark_days,
          landmark_date,
          acquisition_date AS acquisition_date_meta
        FROM read_parquet('{glob}')
        WHERE temporal_partition IN ('initial_train','validation')
          AND landmark_days IN (30, 60)
        """
    ).df()
    base = base.merge(meta, on=["msno", "landmark_days"], how="left")
    if base["landmark_date"].isna().any():
        raise RuntimeError("Missing landmark_date after meta join")
    if "acquisition_date" not in base.columns or base["acquisition_date"].isna().any():
        base["acquisition_date"] = base["acquisition_date_meta"]
    base = base.drop(columns=["acquisition_date_meta"], errors="ignore")

    con.register("structured_lm", base)
    con.execute(f"ATTACH '{m1a_duckdb}' AS m1a (READ_ONLY)")
    facts = con.execute(
        """
        WITH pay AS (
          SELECT
            CAST(msno AS VARCHAR) AS msno,
            CAST(transaction_date AS DATE) AS transaction_date,
            actual_amount_paid
          FROM m1a.main_intermediate.int_payment_events
        ),
        joined AS (
          SELECT
            lm.msno,
            lm.landmark_days,
            lm.temporal_partition,
            p.transaction_date,
            p.actual_amount_paid,
            CASE
              WHEN p.transaction_date > lm.landmark_date
               AND p.transaction_date <= CAST(lm.acquisition_date + INTERVAL 150 DAY AS DATE)
                THEN 'early'
              WHEN p.transaction_date > CAST(lm.acquisition_date + INTERVAL 150 DAY AS DATE)
               AND p.transaction_date <= CAST(lm.acquisition_date + INTERVAL 180 DAY AS DATE)
                THEN 'tail'
              ELSE 'out'
            END AS bucket
          FROM structured_lm lm
          LEFT JOIN pay p
            ON lm.msno = p.msno
           AND p.transaction_date > lm.landmark_date
           AND p.transaction_date <= CAST(lm.acquisition_date + INTERVAL 180 DAY AS DATE)
        )
        SELECT
          msno,
          landmark_days,
          ANY_VALUE(temporal_partition) AS temporal_partition,
          COALESCE(SUM(CASE WHEN bucket='early' THEN actual_amount_paid ELSE 0 END), 0) AS y_early,
          COALESCE(SUM(CASE WHEN bucket='tail' THEN actual_amount_paid ELSE 0 END), 0) AS y_tail,
          COUNT(CASE WHEN bucket='early' THEN 1 END) AS n_early,
          COUNT(CASE WHEN bucket='tail' THEN 1 END) AS n_tail
        FROM joined
        GROUP BY 1, 2
        """
    ).df()

    out = base.merge(facts, on=["msno", "landmark_days", "temporal_partition"], how="left")
    for col in ("y_early", "y_tail", "n_early", "n_tail"):
        out[col] = out[col].fillna(0)
    out["y_early"] = out["y_early"].astype(float)
    out["y_tail"] = out["y_tail"].astype(float)
    out["n_early"] = out["n_early"].astype(int)

    rem = out["remaining_payments_ntd"].to_numpy(dtype=float)
    recon = out["y_early"].to_numpy(dtype=float) + out["y_tail"].to_numpy(dtype=float)
    identity_ok = bool(((recon - rem).max() < 1e-6) and ((recon - rem).min() > -1e-6))

    r = pd.to_numeric(out["remaining_entitlement_days"], errors="coerce")
    p = pd.to_numeric(out["last_eligible_payment_amount_ntd"], errors="coerce")
    if r.isna().any() or (r < 0).any():
        raise RuntimeError("Structured customers must have defined nonnegative remaining_entitlement_days")
    if p.isna().any() or (p <= 0).any():
        raise RuntimeError("Structured customers must have strictly positive last_eligible_payment_amount_ntd")

    recon_report: dict[str, Any] = {
        "identity_y_early_plus_y_tail_eq_remaining": identity_ok,
        "max_abs_identity_diff": float(abs(recon - rem).max()),
        "counts": {},
        "mean_y_early_by_cell": {},
    }
    for partition in cfg.analysis["development_partitions"]:
        for L in cfg.landmarks_days:
            mask = (out["temporal_partition"] == partition) & (out["landmark_days"] == L)
            n = int(mask.sum())
            recon_report["counts"][f"{partition}_L{L}"] = n
            recon_report["mean_y_early_by_cell"][f"{partition}_L{L}"] = float(out.loc[mask, "y_early"].mean())
            exp = cfg.analysis["expected_counts"][partition][str(L)]["S"]
            if n != int(exp):
                raise RuntimeError(f"S count mismatch {partition} L{L}: {n} != {exp}")

    out["total_h150_payments_ntd"] = out["observed_payments_ntd"].astype(float) + out["y_early"]
    return out, recon_report
