"""Deterministic customer ordering for the corrected M3 experiment.

Canonical validation order is lexicographic ascending ``msno`` (string) within
each landmark among survival-risk-set-eligible customers. Specs share this
order. Never rely on Parquet encounter order or historical M3.B array rows.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from customer_intelligence.m3_corrected.config import M3CorrectedConfig

ORDERING_CONVENTION = {
    "key": "msno",
    "key_type": "string",
    "rule": "lexicographic_ascending",
    "scope": "per_landmark_validation_survival_risk_set_eligible",
    "shared_across_specs": True,
    "note": (
        "Authoritative order is derived from M3.A survival_customers after "
        "eligibility filters, sorted by CAST(msno AS VARCHAR) ascending. "
        "Historical M3.B arrays may use a different encounter order; "
        "comparisons must align on msno keys."
    ),
}


def filter_partition_customers(
    customers: pd.DataFrame,
    *,
    partition: str,
    landmark: int,
    require_outcome_usable: bool,
) -> pd.DataFrame:
    """Filter M3.A customers for a landmark/partition with unique msno keys."""
    mask = (customers["temporal_partition"] == partition) & (
        customers["landmark_days"] == int(landmark)
    )
    if require_outcome_usable:
        mask = mask & customers["survival_risk_set_eligible"].astype(bool) & customers[
            "outcome_usable"
        ].astype(bool)
    else:
        mask = mask & customers["survival_risk_set_eligible"].astype(bool)
    out = customers.loc[mask].copy()
    out["msno"] = out["msno"].astype(str)
    if out["msno"].duplicated().any():
        raise RuntimeError(
            f"duplicate msno in partition={partition} landmark={landmark}"
        )
    return out


def sort_customers_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted by the canonical msno convention."""
    if "msno" not in df.columns:
        raise KeyError("msno required for canonical ordering")
    out = df.copy()
    out["msno"] = out["msno"].astype(str)
    return out.sort_values("msno", kind="mergesort").reset_index(drop=True)


def align_frame_to_msno_order(df: pd.DataFrame, order_msno: pd.Series) -> pd.DataFrame:
    """Reindex ``df`` to ``order_msno`` using msno keys (raises on missing/extra)."""
    out = df.copy()
    out["msno"] = out["msno"].astype(str)
    order = order_msno.astype(str)
    indexed = out.set_index("msno")
    missing = order[~order.isin(indexed.index)]
    if len(missing):
        raise RuntimeError(f"missing {len(missing)} customers for alignment")
    return indexed.loc[order].reset_index()


def attach_structured_flags(
    cfg: M3CorrectedConfig, val: pd.DataFrame, landmark: int
) -> pd.DataFrame:
    """Join structured-comparator eligibility from M1.C landmarks by msno."""
    struct = (
        duckdb.connect()
        .execute(
            f"""
            SELECT CAST(msno AS VARCHAR) AS msno, structured_comparator_eligible
            FROM read_parquet('{cfg.m1c_landmarks_glob}')
            WHERE temporal_partition='validation' AND landmark_days={int(landmark)}
              AND survival_risk_set_eligible
            """
        )
        .fetchdf()
        .drop_duplicates("msno")
    )
    out = val.merge(struct, on="msno", how="left")
    if out["structured_comparator_eligible"].isna().any():
        raise RuntimeError("missing structured flag")
    out["structured_comparator_eligible"] = out["structured_comparator_eligible"].astype(
        bool
    )
    acq = pd.to_datetime(out["acquisition_date"])
    out["acquisition_month_label"] = acq.dt.strftime("%Y-%m")
    return out


def prepare_validation_customers(
    cfg: M3CorrectedConfig,
    customers: pd.DataFrame,
    *,
    landmark: int,
) -> pd.DataFrame:
    """Eligible validation customers in canonical order with structured flags."""
    val = filter_partition_customers(
        customers,
        partition="validation",
        landmark=landmark,
        require_outcome_usable=False,
    )
    val = sort_customers_canonical(val)
    return attach_structured_flags(cfg, val, landmark)


def prepare_training_customers(
    customers: pd.DataFrame,
    *,
    landmark: int,
) -> pd.DataFrame:
    """Eligible training customers in canonical order (fit stability / audit)."""
    train = filter_partition_customers(
        customers,
        partition="initial_train",
        landmark=landmark,
        require_outcome_usable=True,
    )
    return sort_customers_canonical(train)
