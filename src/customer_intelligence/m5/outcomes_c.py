"""Held-out outcome access for M5.C (only after the outcome-blind preflight)."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m3a.datasets import _to_date
from customer_intelligence.m3a.outcomes import label_residual_survival
from customer_intelligence.m4.features import add_derived_indicators
from customer_intelligence.m4.renewal import residual_max_day
from customer_intelligence.m5.common_c import write_json
from customer_intelligence.m5.config_c import M5CConfig
from customer_intelligence.m5.protocol import file_sha256

OUTCOME_SELECT = [
    "msno", "landmark_days", "landmark_date", "acquisition_date", "acquisition_month", "temporal_partition",
    "landmark_within_observation", "monetary_label_mature", "survival_risk_set_eligible",
    "structured_comparator_eligible", "landmark_lifecycle_state", "remaining_entitlement_days",
    "observable_plan_days", "observable_plan_list_price", "observable_is_auto_renew", "observable_plan_ambiguous",
    "last_eligible_payment_amount_ntd", "had_observable_plan_change",
    "observed_payments_ntd", "remaining_payments_ntd", "total_h180_payments_ntd",
    "n_observed_payment_events_h180", "n_remaining_payment_events_h180", "monetary_reconciliation_ok",
    "target_observed_remaining_disjoint",
    "observed_residual_duration_days", "effective_churn_event_indicator", "effective_event_date",
    "confirmation_date", "censoring_reason", "outcome_quality", "unconfirmed_effective_churn_flag",
    "unresolved_outcome_history_flag", "incomplete_grace_at_observation_end", "zero_calendar_duration_event",
]

M1C_SURVIVAL_COLS = [
    "observed_residual_duration_days", "effective_churn_event_indicator", "effective_event_date",
    "confirmation_date", "censoring_reason", "outcome_quality", "unconfirmed_effective_churn_flag",
    "unresolved_outcome_history_flag", "incomplete_grace_at_observation_end", "zero_calendar_duration_event",
]


def _connect(cfg: M5CConfig, db: str | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(db, read_only=True) if db else duckdb.connect()
    con.execute(f"PRAGMA threads={int(cfg.resources.get('duckdb_threads', 4))}")
    con.execute(f"PRAGMA memory_limit='{cfg.resources.get('duckdb_memory_limit', '12GB')}'")
    return con


def assert_preflight_gate(cfg: M5CConfig) -> dict[str, Any]:
    """Refuse outcome access unless preflight completed and the spec is unchanged."""
    gate_path = cfg.artifacts_dir / "PREFLIGHT_COMPLETE.json"
    if not gate_path.exists():
        raise RuntimeError("Outcome access refused: PREFLIGHT_COMPLETE.json missing")
    gate = json.loads(gate_path.read_text())
    if not gate.get("preflight_complete"):
        raise RuntimeError("Outcome access refused: preflight not complete")
    spec_now = file_sha256(cfg.path("eval_spec"))
    if spec_now != gate["evaluation_specification_sha256"]:
        raise RuntimeError("Outcome access refused: evaluation specification changed after preflight")
    if file_sha256(cfg.path("m5_b_manifest")) != cfg.raw["owner_expected_manifest_sha256"]:
        raise RuntimeError("Outcome access refused: M5.B manifest digest changed")
    return gate


def record_outcome_access(cfg: M5CConfig, gate: dict[str, Any], *, purpose: str = "evaluation") -> dict[str, Any]:
    path = cfg.artifacts_dir / "outcome_access_record.json"
    now = datetime.now(timezone.utc).isoformat()
    if path.exists():
        rec = json.loads(path.read_text())
        rec.setdefault("subsequent_accesses_utc", []).append(now)
        rec.setdefault("access_log", []).append({"utc": now, "purpose": purpose})
    else:
        rec = {
            "first_outcome_access_utc": now,
            "preflight_reference": {
                "path": str((cfg.artifacts_dir / "PREFLIGHT_COMPLETE.json").relative_to(cfg.repo_root)),
                "preflight_recorded_at_utc": gate["recorded_at_utc"],
                "evaluation_specification_sha256": gate["evaluation_specification_sha256"],
                "preflight_json_sha256": gate.get("preflight_json_sha256"),
                "m5_b_manifest_sha256": gate["m5_b_manifest_sha256"],
            },
            "subsequent_accesses_utc": [],
            "access_log": [{"utc": now, "purpose": purpose}],
        }
    write_json(path, rec)
    return rec


def load_heldout_outcomes(cfg: M5CConfig) -> pd.DataFrame:
    glob = str(cfg.repo_root / cfg.raw["paths"]["m1c_landmarks_glob"])
    cols = ", ".join(f'"{c}"' for c in OUTCOME_SELECT)
    con = _connect(cfg)
    try:
        df = con.execute(
            f"""
            SELECT {cols}
            FROM read_parquet('{glob}')
            WHERE temporal_partition = 'held_out'
              AND landmark_days IN (30, 60)
              AND acquisition_date >= DATE '2016-07-01'
              AND acquisition_date <= DATE '2016-09-30'
              AND landmark_within_observation
            """
        ).df()
    finally:
        con.close()
    df["msno"] = df["msno"].astype(str)
    df = df.rename(columns={c: f"m1c_{c}" for c in M1C_SURVIVAL_COLS})
    return add_derived_indicators(df)


def payment_windows(cfg: M5CConfig, customers: pd.DataFrame) -> pd.DataFrame:
    """Per-customer payment sums over contract windows from int_payment_events."""
    cust = customers[["msno", "acquisition_date"]].drop_duplicates("msno").copy()
    cust["acquisition_date"] = pd.to_datetime(cust["acquisition_date"]).dt.date
    con = _connect(cfg, str(cfg.path("m1a_duckdb")))
    try:
        con.register("cust", cust)
        out = con.execute(
            """
            WITH ev AS (
              SELECT c.msno, c.acquisition_date AS A, p.transaction_date AS t,
                     CAST(p.actual_amount_paid AS BIGINT) AS amt
              FROM cust c
              JOIN main_intermediate.int_payment_events p ON p.msno = c.msno
              WHERE p.transaction_date >= c.acquisition_date
                AND p.transaction_date <= c.acquisition_date + INTERVAL 180 DAY
            )
            SELECT c.msno,
              COALESCE(SUM(amt), 0) AS p180,
              COALESCE(SUM(CASE WHEN t <= A + INTERVAL 30 DAY THEN amt END), 0) AS obs_l30,
              COALESCE(SUM(CASE WHEN t <= A + INTERVAL 60 DAY THEN amt END), 0) AS obs_l60,
              COALESCE(SUM(CASE WHEN t > A + INTERVAL 30 DAY THEN amt END), 0) AS rem180_l30,
              COALESCE(SUM(CASE WHEN t > A + INTERVAL 60 DAY THEN amt END), 0) AS rem180_l60,
              COALESCE(SUM(CASE WHEN t > A + INTERVAL 30 DAY AND t <= A + INTERVAL 150 DAY THEN amt END), 0) AS rem150_l30,
              COALESCE(SUM(CASE WHEN t > A + INTERVAL 60 DAY AND t <= A + INTERVAL 150 DAY THEN amt END), 0) AS rem150_l60,
              COUNT(CASE WHEN t > A + INTERVAL 30 DAY AND t <= A + INTERVAL 150 DAY THEN 1 END) AS n150_l30,
              COUNT(CASE WHEN t > A + INTERVAL 60 DAY AND t <= A + INTERVAL 150 DAY THEN 1 END) AS n150_l60,
              COALESCE(SUM(CASE WHEN t > A + INTERVAL 150 DAY THEN amt END), 0) AS tail_150_180,
              COALESCE(SUM(CASE WHEN t > A + INTERVAL 30 DAY AND t <= A + INTERVAL 60 DAY THEN amt END), 0) AS between_l30_l60
            FROM cust c LEFT JOIN ev USING (msno)
            GROUP BY c.msno
            """
        ).df()
    finally:
        con.close()
    out["msno"] = out["msno"].astype(str)
    return out


def plan_price_flags(cfg: M5CConfig, frame: pd.DataFrame, landmark: int) -> pd.DataFrame:
    """Corrected subsequent transitions: window (T, A+180], int_payment_events, null-safe."""
    f = frame.loc[frame["landmark_days"] == landmark, ["msno", "landmark_date", "acquisition_date", "observable_plan_days", "observable_plan_list_price"]].copy()
    f["landmark_date"] = pd.to_datetime(f["landmark_date"]).dt.date
    f["acquisition_date"] = pd.to_datetime(f["acquisition_date"]).dt.date
    con = _connect(cfg, str(cfg.path("m1a_duckdb")))
    try:
        con.register("lm", f)
        out = con.execute(
            """
            SELECT s.msno,
              COALESCE(BOOL_OR(p.payment_plan_days IS NOT NULL AND s.observable_plan_days IS NOT NULL
                               AND p.payment_plan_days <> s.observable_plan_days), FALSE) AS plan_chg,
              COALESCE(BOOL_OR(p.plan_list_price IS NOT NULL AND s.observable_plan_list_price IS NOT NULL
                               AND p.plan_list_price <> s.observable_plan_list_price), FALSE) AS price_chg,
              COALESCE(BOOL_OR(p.payment_plan_days IS NOT NULL AND s.observable_plan_days IS NOT NULL
                               AND p.payment_plan_days > s.observable_plan_days), FALSE) AS longer_plan,
              COUNT(p.msno) AS n_future_payments
            FROM lm s
            LEFT JOIN main_intermediate.int_payment_events p
              ON s.msno = p.msno
             AND p.transaction_date > s.landmark_date
             AND p.transaction_date <= s.acquisition_date + INTERVAL 180 DAY
            GROUP BY 1
            """
        ).df()
    finally:
        con.close()
    out["msno"] = out["msno"].astype(str)
    return out


def survival_labels(cfg: M5CConfig, r_frame: pd.DataFrame) -> pd.DataFrame:
    """M3.A residual labels at C = observation end for held-out R rows."""
    sv = cfg.raw["survival"]
    C = date.fromisoformat(sv["observation_cutoff"])
    life = pd.read_parquet(
        cfg.repo_root / "data/interim/m1b/int_customer_lifecycle.parquet",
        columns=["msno", "first_effective_churn_date", "first_confirmation_date", "acquisition_anchor_unresolved", "first_episode_status", "unresolved"],
    )
    life["msno"] = life["msno"].astype(str)
    j = r_frame[["msno", "landmark_days", "landmark_date", "acquisition_date"]].merge(life, on="msno", how="left", validate="many_to_one", indicator=True)
    if (j["_merge"] != "both").any():
        raise RuntimeError(f"{int((j['_merge'] != 'both').sum())} R rows missing from M1.B lifecycle")
    rows = []
    for r in j.itertuples(index=False):
        L = int(r.landmark_days)
        out = label_residual_survival(
            acquisition_date=_to_date(r.acquisition_date),
            landmark_date=_to_date(r.landmark_date),
            observation_cutoff=C,
            residual_max_day=residual_max_day(L),
            first_effective_churn_date=_to_date(r.first_effective_churn_date),
            first_confirmation_date=_to_date(r.first_confirmation_date),
            acquisition_anchor_unresolved=bool(r.acquisition_anchor_unresolved),
            unresolved=bool(r.unresolved),
            first_episode_status=r.first_episode_status,
            grace_period_days=int(sv["grace_period_days"]),
            survival_horizon_days=int(sv["survival_horizon_days"]),
        ).to_dict()
        out["msno"] = r.msno
        out["landmark_days"] = L
        rows.append(out)
    lab = pd.DataFrame(rows)
    lab["msno"] = lab["msno"].astype(str)
    return lab


def outcome_reconciliation(df: pd.DataFrame, pay: pd.DataFrame, expected_counts: dict[str, Any]) -> dict[str, Any]:
    """Label availability, maturity and monetary identities on the held-out frame."""
    out: dict[str, Any] = {"landmarks": {}}
    issues: list[str] = []
    j = df.merge(pay, on="msno", how="left", validate="many_to_one")
    for L in (30, 60):
        x = j.loc[j["landmark_days"] == L]
        F = x.loc[x["monetary_label_mature"].astype(bool)]
        n_missing = int(F["remaining_payments_ntd"].isna().sum())
        obs = F[f"obs_l{L}"].to_numpy(float)
        rem = F[f"rem180_l{L}"].to_numpy(float)
        y = F["remaining_payments_ntd"].to_numpy(float)
        cell = {
            "n_rows_loaded": int(len(x)),
            "n_mature_F": int(len(F)),
            "n_immature": int((~x["monetary_label_mature"].astype(bool)).sum()),
            "n_missing_remaining_label_in_F": n_missing,
            "monetary_reconciliation_ok_all": bool(F["monetary_reconciliation_ok"].astype(bool).all()),
            "target_observed_remaining_disjoint_all": bool(F["target_observed_remaining_disjoint"].astype(bool).all()),
            "identity_P180_eq_PL_plus_remaining_max_abs": float(np.max(np.abs(F["total_h180_payments_ntd"].to_numpy(float) - F["observed_payments_ntd"].to_numpy(float) - y))),
            "events_P180_eq_events_PL_plus_events_remaining_max_abs": float(np.max(np.abs(F["p180"].to_numpy(float) - obs - rem))),
            "remaining_events_vs_m1c_label_max_abs": float(np.max(np.abs(rem - y))),
            "observed_events_vs_m1c_PL_max_abs": float(np.max(np.abs(obs - F["observed_payments_ntd"].to_numpy(float)))),
            "remaining_H180_eq_H150_plus_tail_max_abs": float(np.max(np.abs(y - F[f"rem150_l{L}"].to_numpy(float) - F["tail_150_180"].to_numpy(float)))),
            "remaining_nonnegative": bool((y >= 0).all()),
            "zero_remaining_prevalence": float(np.mean(y == 0)),
            "mean_remaining": float(np.mean(y)),
            "acquisition_window": [str(pd.to_datetime(F["acquisition_date"]).min().date()), str(pd.to_datetime(F["acquisition_date"]).max().date())],
            "latest_h180_end": str((pd.to_datetime(F["acquisition_date"]).max() + pd.Timedelta(days=180)).date()),
            "latest_h150_end": str((pd.to_datetime(F["acquisition_date"]).max() + pd.Timedelta(days=150)).date()),
            "n_matches_expected": int(len(F)) == int(expected_counts[str(L)]["F"]),
        }
        for k in ("identity_P180_eq_PL_plus_remaining_max_abs", "events_P180_eq_events_PL_plus_events_remaining_max_abs",
                  "remaining_events_vs_m1c_label_max_abs", "observed_events_vs_m1c_PL_max_abs", "remaining_H180_eq_H150_plus_tail_max_abs"):
            if cell[k] != 0.0:
                issues.append(f"L{L} {k}={cell[k]}")
        if n_missing:
            issues.append(f"L{L} {n_missing} F rows missing remaining label")
        if not cell["n_matches_expected"]:
            issues.append(f"L{L} mature F count {len(F)} != expected")
        out["landmarks"][str(L)] = cell
    f30 = j.loc[(j["landmark_days"] == 30) & j["monetary_label_mature"].astype(bool)].set_index("msno")
    f60 = j.loc[(j["landmark_days"] == 60) & j["monetary_label_mature"].astype(bool)].set_index("msno")
    common = f30.index.intersection(f60.index)
    d = (f30.loc[common, "remaining_payments_ntd"].to_numpy(float) - f30.loc[common, "between_l30_l60"].to_numpy(float) - f60.loc[common, "remaining_payments_ntd"].to_numpy(float))
    out["cross_landmark_identity"] = {
        "n_common": int(len(common)),
        "identical_F": bool(len(common) == len(f30) == len(f60)),
        "remaining_L30_eq_between_plus_remaining_L60_max_abs": float(np.max(np.abs(d))),
        "mean_between_l30_l60": float(f30.loc[common, "between_l30_l60"].mean()),
    }
    if out["cross_landmark_identity"]["remaining_L30_eq_between_plus_remaining_L60_max_abs"] != 0.0:
        issues.append("cross-landmark monetary identity failed")
    out["issues"] = issues
    out["ok"] = not issues
    return out


def survival_reconciliation(lab: pd.DataFrame, m1c: pd.DataFrame) -> dict[str, Any]:
    """Usability/follow-up of M3.A labels and agreement with M1.C survival columns."""
    out: dict[str, Any] = {"landmarks": {}}
    issues: list[str] = []
    j = lab.merge(m1c, on=["msno", "landmark_days"], how="left", validate="one_to_one")
    for L in (30, 60):
        x = j.loc[j["landmark_days"] == L]
        usable = x["outcome_usable"].astype(bool)
        ev = x["event_indicator"]
        D = residual_max_day(L)
        m1_ev = pd.to_numeric(x["m1c_effective_churn_event_indicator"], errors="coerce")
        m1_dur = pd.to_numeric(x["m1c_observed_residual_duration_days"], errors="coerce")
        agree_ev = bool((m1_ev.to_numpy() == pd.to_numeric(ev, errors="coerce").to_numpy()).all())
        dur = pd.to_numeric(x["residual_duration_days"], errors="coerce")
        agree_dur = bool((m1_dur.to_numpy() == dur.to_numpy()).all())
        cell = {
            "n_R": int(len(x)),
            "n_usable": int(usable.sum()),
            "n_unusable": int((~usable).sum()),
            "outcome_class_counts": {str(k): int(v) for k, v in x["outcome_class"].value_counts().items()},
            "followup_complete_h150_all": bool(x["followup_complete_h150"].astype(bool).all()),
            "n_events": int((ev == 1).sum()),
            "event_rate_by_H150": float((ev == 1).mean()),
            "n_zero_calendar_duration_events": int(x["zero_calendar_duration_event"].astype(bool).sum()),
            "n_events_on_day_D": int(((ev == 1) & (dur == D)).sum()),
            "max_confirmation_date": str(pd.to_datetime(x["confirmation_date"]).max()),
            "effective_event_cutoff": str(x["effective_event_cutoff"].iloc[0]),
            "latest_h150_end": str(pd.to_datetime(x["h150_end"]).max().date()),
            "m1c_agreement": {"event_indicator_identical": agree_ev, "duration_identical": agree_dur},
        }
        if cell["n_unusable"]:
            issues.append(f"L{L}: {cell['n_unusable']} unusable survival labels in R")
        if not cell["followup_complete_h150_all"]:
            issues.append(f"L{L}: incomplete H150 follow-up")
        out["landmarks"][str(L)] = cell
    out["issues"] = issues
    out["ok"] = not issues
    return out
