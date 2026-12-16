"""M5.D1 POST HOC / EXPLORATORY: subsequent commercial transitions and aggregate monetary bias.

Transition membership is retrospective (window (landmark_date, acquisition_date + 180 days] on
int_payment_events, M4.F/M5.C corrected definition) and is never observable at prediction time.
"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m5.config_c import M5CConfig
from customer_intelligence.m5.heterogeneity_d1 import LABEL, check_partition, seg_row, segment_masks, sse_contrast
from customer_intelligence.m5.outcomes_c import plan_price_flags

FLAG_COLS = ["plan_chg", "price_chg", "longer_plan", "n_future_payments"]


def attach_flags(F: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    out = F.merge(flags[["msno", *FLAG_COLS]], on="msno", how="left", validate="one_to_one")
    if len(out) != len(F) or out[["plan_chg", "price_chg", "longer_plan"]].isna().any().any():
        raise RuntimeError("missing commercial-transition flags")
    for c in ("plan_chg", "price_chg", "longer_plan"):
        out[c] = out[c].astype(bool)
    return out


def transition_groups(F: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    plan = F["plan_chg"].to_numpy(bool)
    price = F["price_chg"].to_numpy(bool)
    longer = F["longer_plan"].to_numpy(bool)
    anyc = plan | price
    exclusive = {"any_plan_or_price_change": anyc, "no_plan_or_price_change": ~anyc}
    check_partition(exclusive, len(F))
    overlapping = {"subsequent_plan_change": plan, "subsequent_price_change": price, "transition_to_longer_plan": longer}
    return exclusive, overlapping


def group_table(y: np.ndarray, p: np.ndarray, groups: dict[str, np.ndarray], *, exclusive: bool, unstable_ratio: float) -> dict[str, Any]:
    e = p - y
    tot_sse, tot_signed, tot_abs = float(np.sum(e**2)), float(np.sum(e)), float(np.sum(np.abs(e)))
    tot_neg = float(np.sum(np.minimum(e, 0.0)))
    rows = {}
    for g, m in groups.items():
        row = seg_row(y, p, m, tot_sse)
        row["abs_error_share"] = row["abs_error_sum"] / tot_abs if tot_abs else None
        row["signed_share_of_aggregate_bias"] = row["signed_error_sum"] / tot_signed if (exclusive and tot_signed) else None
        row["share_of_negative_error_mass"] = float(np.sum(np.minimum(e[m], 0.0)) / tot_neg) if (exclusive and tot_neg) else None
        rows[g] = row
    out: dict[str, Any] = {
        "overlapping": not exclusive,
        "totals": {"n": int(len(y)), "sse": tot_sse, "signed_error_sum": tot_signed, "abs_error_sum": tot_abs, "negative_error_sum": tot_neg,
                   "mean_signed_error": tot_signed / len(y)},
        "groups": rows,
    }
    if exclusive:
        parts = [r["signed_error_sum"] for r in rows.values()]
        abs_parts = sum(abs(v) for v in parts)
        out["reconciliation"] = {
            "sse_residual": sum(r["sse"] for r in rows.values()) - tot_sse,
            "signed_residual": sum(parts) - tot_signed,
            "abs_residual": sum(r["abs_error_sum"] for r in rows.values()) - tot_abs,
        }
        out["signed_shares_stable"] = bool(all(np.sign(v) == np.sign(tot_signed) for v in parts if v != 0) and abs(tot_signed) >= unstable_ratio * abs_parts)
    return out


def transitions_analysis(F: pd.DataFrame, models: list[str], pairs: list[list[str]], *, unstable_ratio: float) -> dict[str, Any]:
    y = F["y"].to_numpy(float)
    exclusive, overlapping = transition_groups(F)
    seg = segment_masks(F, "F")
    cross = {f"{s}__{t}": sm & tm for s, sm in seg.items() for t, tm in exclusive.items()}
    check_partition(cross, len(F))
    out: dict[str, Any] = {
        "label": LABEL,
        "window": "(landmark_date, acquisition_date + 180 days]",
        "payments": "main_intermediate.int_payment_events",
        "n_F": int(len(F)),
        "n_with_any_future_payment": int((F["n_future_payments"] > 0).sum()),
        "exclusive": {}, "overlapping": {}, "contrasts_by_exclusive_group": {}, "cross_tab": {},
    }
    for m in models:
        p = F[f"pred::{m}"].to_numpy(float)
        out["exclusive"][m] = group_table(y, p, exclusive, exclusive=True, unstable_ratio=unstable_ratio)
        out["overlapping"][m] = group_table(y, p, overlapping, exclusive=False, unstable_ratio=unstable_ratio)
        out["cross_tab"][m] = group_table(y, p, cross, exclusive=True, unstable_ratio=unstable_ratio)
    for a, b in pairs:
        pa, pb = F[f"pred::{a}"].to_numpy(float), F[f"pred::{b}"].to_numpy(float)
        c = sse_contrast(y, pa, pb, exclusive)
        for g, m in exclusive.items():
            c["parts"][g]["mean_signed_error_A"] = float(np.mean(pa[m] - y[m]))
            c["parts"][g]["mean_signed_error_B"] = float(np.mean(pb[m] - y[m]))
            c["parts"][g]["signed_error_sum_change_A_minus_B"] = float(np.sum(pa[m] - pb[m]))
        out["contrasts_by_exclusive_group"][f"{a} vs {b}"] = c
        out["cross_tab"][f"{a} vs {b}"] = sse_contrast(y, pa, pb, cross)
    out["segment_transition_rates"] = {s: {"n": int(sm.sum()), "any_change_share": float(exclusive["any_plan_or_price_change"][sm].mean())} for s, sm in seg.items()}
    return out


def validation_landmark_rows(cfg: M5CConfig, glob: str, ids: dict[int, list[str]]) -> dict[int, pd.DataFrame]:
    """Point-in-time landmark fields for existing validation F customers (development data only)."""
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            SELECT msno, landmark_days, landmark_date, acquisition_date, observable_plan_days, observable_plan_list_price
            FROM read_parquet('{cfg.repo_root / glob}')
            WHERE temporal_partition = 'validation' AND landmark_days IN (30, 60)
            """
        ).df()
    finally:
        con.close()
    df["msno"] = df["msno"].astype(str)
    out = {}
    for L, keep in ids.items():
        x = df.loc[(df["landmark_days"] == L) & df["msno"].isin(set(keep))]
        if len(x) != len(keep) or x["msno"].duplicated().any():
            raise RuntimeError(f"validation L{L}: landmark rows do not match F ({len(x)} vs {len(keep)})")
        out[L] = x.reset_index(drop=True)
    return out


def validation_flags(cfg: M5CConfig, rows: dict[int, pd.DataFrame]) -> dict[int, pd.DataFrame]:
    return {L: plan_price_flags(cfg, x, L) for L, x in rows.items()}
