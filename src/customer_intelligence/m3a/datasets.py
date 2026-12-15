"""Customer-level survival inputs and train/prediction row builders."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Iterator

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from customer_intelligence.m3a.config import M3AConfig
from customer_intelligence.m3a.features import temporal_entitlement_indicators
from customer_intelligence.m3a.outcomes import (
    expand_training_days,
    label_residual_survival,
    prediction_day_grid,
)


CUSTOMER_KEY_COLS = ["msno", "landmark_days"]
OUTCOME_COLS = [
    "outcome_usable",
    "event_indicator",
    "residual_duration_days",
    "outcome_class",
    "censoring_reason",
    "effective_event_date",
    "confirmation_date",
    "observation_cutoff",
    "effective_event_cutoff",
    "h150_end",
    "residual_max_day",
    "followup_complete_h150",
    "zero_calendar_duration_event",
]


def _to_date(v: Any) -> date | None:
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, pd.Timestamp):
        return v.date()
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])


def load_eligible_landmarks(cfg: M3AConfig) -> pd.DataFrame:
    """Load inclusive-active eligible development landmarks with predictors."""
    parts = ", ".join(f"'{p}'" for p in cfg.development_partitions)
    allow = cfg.predictor_allowlist
    allow_sql = ", ".join(f"lm.{c}" for c in allow)
    glob = cfg.m1c_landmarks_glob
    life = str(cfg.m1b_lifecycle_parquet)
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            SELECT
              lm.msno,
              lm.landmark_days,
              lm.landmark_date,
              lm.acquisition_date,
              lm.temporal_partition,
              lm.survival_risk_set_eligible,
              {allow_sql},
              l.first_effective_churn_date,
              l.first_confirmation_date,
              l.acquisition_anchor_unresolved,
              l.first_episode_status,
              l.unresolved
            FROM read_parquet('{glob}') lm
            JOIN read_parquet('{life}') l USING (msno)
            WHERE lm.temporal_partition IN ({parts})
              AND lm.survival_risk_set_eligible
            """
        ).df()
    finally:
        con.close()

    # Hard partition isolation: drop anything unexpected
    df = df.loc[df["temporal_partition"].isin(cfg.development_partitions)].copy()
    if cfg.held_out_partition in set(df["temporal_partition"]):
        raise RuntimeError("Held-out partition leaked into M3.A eligible landmarks")
    return df


def build_customer_outcome_table(cfg: M3AConfig, landmarks: pd.DataFrame) -> pd.DataFrame:
    """Attach as-of-C residual outcomes; keep eligibility separate from usability."""
    rows: list[dict[str, Any]] = []
    for r in landmarks.itertuples(index=False):
        part = str(r.temporal_partition)
        C = cfg.observation_cutoff(part)
        L = int(r.landmark_days)
        residual_max = cfg.residual_max(L)
        acq = _to_date(r.acquisition_date)
        T = _to_date(r.landmark_date)
        assert acq is not None and T is not None
        out = label_residual_survival(
            acquisition_date=acq,
            landmark_date=T,
            observation_cutoff=C,
            residual_max_day=residual_max,
            first_effective_churn_date=_to_date(r.first_effective_churn_date),
            first_confirmation_date=_to_date(r.first_confirmation_date),
            acquisition_anchor_unresolved=bool(r.acquisition_anchor_unresolved),
            unresolved=bool(r.unresolved),
            first_episode_status=r.first_episode_status,
            grace_period_days=cfg.grace_period_days,
            survival_horizon_days=cfg.survival_horizon_days,
        )
        row = {
            "msno": r.msno,
            "landmark_days": L,
            "landmark_date": T,
            "acquisition_date": acq,
            "temporal_partition": part,
            "survival_risk_set_eligible": True,
        }
        for col in cfg.predictor_allowlist:
            row[col] = getattr(r, col)
        row.update(out.to_dict())
        rows.append(row)
    return pd.DataFrame(rows)


def outcome_diagnostics(customers: pd.DataFrame) -> dict[str, Any]:
    """Cohort, event, and availability diagnostics with explicit denominators."""
    diag: dict[str, Any] = {"by_landmark": {}}
    for L, sub in customers.groupby("landmark_days"):
        by_part: dict[str, Any] = {}
        for part, psub in sub.groupby("temporal_partition"):
            usable = psub.loc[psub["outcome_usable"]]
            by_part[str(part)] = {
                "n_eligible": int(len(psub)),
                "n_usable": int(len(usable)),
                "n_unusable": int((~psub["outcome_usable"]).sum()),
                "outcome_class_counts": psub["outcome_class"]
                .value_counts(dropna=False)
                .astype(int)
                .to_dict(),
                "n_events": int((usable["event_indicator"] == 1).sum()),
                "n_event_free_h150": int(
                    (usable["outcome_class"] == "event_free_h150").sum()
                ),
                "n_censored_early": int(
                    (usable["outcome_class"] == "censored_early").sum()
                ),
                "n_unconfirmed_censored": int(
                    (usable["outcome_class"] == "unconfirmed_censored").sum()
                ),
                "n_day0_events": int(
                    usable["zero_calendar_duration_event"].fillna(False).sum()
                ),
                "share_followup_complete_h150": float(
                    usable["followup_complete_h150"].mean()
                )
                if len(usable)
                else None,
            }
        combined = sub.loc[sub["outcome_usable"]]
        diag["by_landmark"][str(L)] = {
            "by_partition": by_part,
            "n_eligible_total": int(len(sub)),
            "n_usable_total": int(len(combined)),
            "n_events_combined": int((combined["event_indicator"] == 1).sum()),
            "n_day0_events_combined": int(
                combined["zero_calendar_duration_event"].fillna(False).sum()
            ),
        }
    return diag


def iter_training_rows(
    customers: pd.DataFrame,
    *,
    partition: str = "initial_train",
    landmark_days: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield training person-day rows for usable outcomes only."""
    sub = customers.loc[
        (customers["temporal_partition"] == partition) & customers["outcome_usable"]
    ]
    if landmark_days is not None:
        sub = sub.loc[sub["landmark_days"] == landmark_days]
    for r in sub.itertuples(index=False):
        pairs = expand_training_days(
            event_indicator=int(r.event_indicator),
            residual_duration_days=int(r.residual_duration_days),
        )
        rem = r.remaining_entitlement_days
        if rem is not None and not (isinstance(rem, float) and np.isnan(rem)):
            rem_val: int | None = int(rem)
        else:
            rem_val = None
        for day, y in pairs:
            row = {
                "msno": r.msno,
                "landmark_days": int(r.landmark_days),
                "temporal_partition": partition,
                "event_today": int(y),
            }
            row.update(temporal_entitlement_indicators(day, rem_val))
            yield row


def iter_prediction_rows(
    customers: pd.DataFrame,
    *,
    partition: str = "validation",
    landmark_days: int | None = None,
    include_predictors: bool = True,
    predictor_cols: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield full residual grids for eligible validation customers.

    Outcome columns are not required. Grid length depends only on landmark.
    """
    sub = customers.loc[customers["temporal_partition"] == partition]
    if landmark_days is not None:
        sub = sub.loc[sub["landmark_days"] == landmark_days]
    # Prediction path: all eligible customers, independent of outcome usability.
    pred_cols = predictor_cols or []
    for r in sub.itertuples(index=False):
        L = int(r.landmark_days)
        grid = prediction_day_grid(int(r.residual_max_day))
        rem = getattr(r, "remaining_entitlement_days", None)
        if rem is not None and not (isinstance(rem, float) and np.isnan(rem)):
            rem_val: int | None = int(rem)
        else:
            rem_val = None
        base = {
            "msno": r.msno,
            "landmark_days": L,
            "temporal_partition": partition,
        }
        if include_predictors:
            for c in pred_cols:
                base[c] = getattr(r, c, None)
        for day in grid:
            row = dict(base)
            # Do not duplicate remaining_entitlement_days from predictors — temporal helper owns it.
            row.update(temporal_entitlement_indicators(day, rem_val))
            yield row


def write_training_rows_parquet(
    customers: pd.DataFrame,
    path: Path,
    *,
    partition: str,
    landmark_days: int,
    batch_customers: int = 20000,
) -> dict[str, int]:
    """Materialize training rows without holding the full expansion in memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sub = customers.loc[
        (customers["temporal_partition"] == partition)
        & (customers["landmark_days"] == landmark_days)
        & customers["outcome_usable"]
    ]
    n_customers = int(len(sub))
    n_rows = 0
    writer: pq.ParquetWriter | None = None
    batch: list[dict[str, Any]] = []
    n_in_batch_cust = 0

    def flush() -> None:
        nonlocal batch, writer, n_in_batch_cust
        if not batch:
            return
        table = pa.Table.from_pylist(batch)
        if writer is None:
            writer = pq.ParquetWriter(path, table.schema, compression="zstd")
        writer.write_table(table)
        batch = []
        n_in_batch_cust = 0

    for r in sub.itertuples(index=False):
        pairs = expand_training_days(
            event_indicator=int(r.event_indicator),
            residual_duration_days=int(r.residual_duration_days),
        )
        rem = r.remaining_entitlement_days
        rem_val = (
            None
            if rem is None or (isinstance(rem, float) and np.isnan(rem))
            else int(rem)
        )
        for day, y in pairs:
            row = {
                "msno": r.msno,
                "landmark_days": landmark_days,
                "temporal_partition": partition,
                "event_today": int(y),
            }
            row.update(temporal_entitlement_indicators(day, rem_val))
            batch.append(row)
            n_rows += 1
        n_in_batch_cust += 1
        if n_in_batch_cust >= batch_customers:
            flush()
    flush()
    if writer is not None:
        writer.close()
    elif path.exists():
        path.unlink()
    return {"n_customers": n_customers, "n_rows": n_rows}


def write_prediction_grid_parquet(
    customers: pd.DataFrame,
    path: Path,
    *,
    partition: str,
    landmark_days: int,
    predictor_cols: list[str],
    batch_customers: int = 5000,
) -> dict[str, int]:
    """Materialize validation prediction grids (features only; no labels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sub = customers.loc[
        (customers["temporal_partition"] == partition)
        & (customers["landmark_days"] == landmark_days)
    ]
    n_customers = int(len(sub))
    residual_max = int(sub["residual_max_day"].iloc[0]) if n_customers else 0
    expected_per = residual_max + 1
    n_rows = 0
    writer: pq.ParquetWriter | None = None
    batch: list[dict[str, Any]] = []
    n_in_batch_cust = 0

    # Predictors excluding remaining_entitlement_days (re-emitted via temporal helper)
    static_cols = [c for c in predictor_cols if c != "remaining_entitlement_days"]

    def flush() -> None:
        nonlocal batch, writer, n_in_batch_cust
        if not batch:
            return
        table = pa.Table.from_pylist(batch)
        if writer is None:
            writer = pq.ParquetWriter(path, table.schema, compression="zstd")
        writer.write_table(table)
        batch = []
        n_in_batch_cust = 0

    for r in sub.itertuples(index=False):
        rem = r.remaining_entitlement_days
        rem_val = (
            None
            if rem is None or (isinstance(rem, float) and np.isnan(rem))
            else int(rem)
        )
        static = {c: getattr(r, c) for c in static_cols}
        for day in prediction_day_grid(int(r.residual_max_day)):
            row = {
                "msno": r.msno,
                "landmark_days": landmark_days,
                "temporal_partition": partition,
                **static,
            }
            row.update(temporal_entitlement_indicators(day, rem_val))
            batch.append(row)
            n_rows += 1
        n_in_batch_cust += 1
        if n_in_batch_cust >= batch_customers:
            flush()
    flush()
    if writer is not None:
        writer.close()
    return {
        "n_customers": n_customers,
        "n_rows": n_rows,
        "rows_per_customer": expected_per,
    }


def prediction_features_frame(
    customers: pd.DataFrame,
    *,
    partition: str,
    landmark_days: int,
    predictor_cols: list[str],
) -> pd.DataFrame:
    """Build an in-memory prediction feature sample without outcome columns.

    Used for invariance tests; production grids are written via parquet batches.
    """
    cols = [
        "msno",
        "landmark_days",
        "temporal_partition",
        "residual_max_day",
        "remaining_entitlement_days",
        *predictor_cols,
    ]
    # de-dup remaining
    seen = set()
    use_cols = []
    for c in cols:
        if c not in customers.columns:
            continue
        if c in seen:
            continue
        seen.add(c)
        use_cols.append(c)
    sub = customers.loc[
        (customers["temporal_partition"] == partition)
        & (customers["landmark_days"] == landmark_days),
        use_cols,
    ].copy()
    # Drop any leftover outcome columns if present
    for c in OUTCOME_COLS:
        if c in sub.columns and c not in {
            "residual_max_day",
        }:
            sub = sub.drop(columns=[c])
    return sub
