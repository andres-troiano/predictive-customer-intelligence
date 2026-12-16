"""Retrospective constant-price diagnostics (uses future N; not deployable)."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.stats import concentration_shares, constant_price_errors


def _summarize_block(
    df: pd.DataFrame,
    *,
    price_col: str,
    ids: pd.Series,
) -> dict[str, Any]:
    res = constant_price_errors(
        df["y"].to_numpy(dtype=float),
        df["n_remaining"].to_numpy(dtype=int),
        df[price_col].to_numpy(dtype=float),
    )
    if res["n_eligible"] == 0:
        return {**res, "abs_error_concentration": None, "by_n_remaining": []}

    abs_err = res["abs_err"]
    eligible_ids = ids.to_numpy()[res["valid_mask"]]
    conc = concentration_shares(
        abs_err, fractions=[0.01, 0.05], ids=eligible_ids.astype(str).tolist()
    )
    # Stratify by N among eligible
    n_rem = res["n_remaining"]
    by_n: list[dict[str, Any]] = []
    max_bin = 6
    cats = list(range(0, max_bin + 1)) + [max_bin + 1]
    for k in cats:
        if k <= max_bin:
            mask = n_rem == k
            label = str(k)
        else:
            mask = n_rem > max_bin
            label = f">{max_bin}"
        if not mask.any():
            continue
        ae = abs_err[mask]
        ye = res["y"][mask]
        yh = res["yhat"][mask]
        by_n.append(
            {
                "n_remaining_category": label,
                "n_customers": int(mask.sum()),
                "mean_y": float(ye.mean()),
                "mean_y_constant": float(yh.mean()),
                "mae": float(ae.mean()),
                "mean_signed_error": float((yh - ye).mean()),
                "frac_exact_match": float(np.mean(np.isclose(yh, ye))),
            }
        )
    out = {k: v for k, v in res.items() if k not in {"y", "yhat", "abs_err", "n_remaining", "valid_mask"}}
    out["abs_error_concentration"] = {
        "top_1pct_share_of_total_abs_error": conc["by_fraction"]["0.01"]["share_of_total_y"],
        "top_5pct_share_of_total_abs_error": conc["by_fraction"]["0.05"]["share_of_total_y"],
        "tie_rule": conc["tie_rule"],
    }
    out["by_n_remaining"] = by_n
    return out


def run_constant_price_diagnostics(
    con: duckdb.DuckDBPyConnection, cfg: M4AConfig
) -> dict[str, Any]:
    proxies = [
        "last_eligible_payment_amount_ntd",
        "observable_plan_list_price",
        "mean_eligible_payment_amount_ntd",
    ]
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            df = con.execute(
                f"""
                SELECT
                  lm.msno,
                  lm.remaining_payments_ntd AS y,
                  f.n_remaining,
                  lm.last_eligible_payment_amount_ntd,
                  lm.observable_plan_list_price,
                  lm.mean_eligible_payment_amount_ntd
                FROM analysis.dev_landmarks lm
                JOIN analysis.remaining_payment_facts f
                  ON lm.msno = f.msno
                 AND lm.landmark_days = f.landmark_days
                 AND lm.temporal_partition = f.temporal_partition
                WHERE lm.temporal_partition = '{partition}'
                  AND lm.landmark_days = {int(landmark)}
                  AND lm.structured_comparator_eligible
                """
            ).df()
            n_struct = int(len(df))
            availability = {
                col: {
                    "n_non_null": int(df[col].notna().sum()),
                    "frac_non_null": float(df[col].notna().mean()) if n_struct else None,
                }
                for col in proxies
            }
            # Common denominator: all three proxies non-null
            common = df.dropna(subset=proxies)
            by_proxy: dict[str, Any] = {}
            for col in proxies:
                all_cust = _summarize_block(df, price_col=col, ids=df["msno"])
                pos = df.loc[df["n_remaining"] > 0]
                pos_block = (
                    _summarize_block(pos, price_col=col, ids=pos["msno"])
                    if len(pos)
                    else {"n_eligible": 0}
                )
                common_block = (
                    _summarize_block(common, price_col=col, ids=common["msno"])
                    if len(common)
                    else {"n_eligible": 0}
                )
                by_proxy[col] = {
                    "all_structured": all_cust,
                    "positive_n_only": pos_block,
                    "common_denominator_all_proxies_non_null": common_block,
                }
            cells.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "n_structured": n_struct,
                    "proxy_availability": availability,
                    "n_common_denominator": int(len(common)),
                    "by_proxy": by_proxy,
                    "disclaimer": (
                        "Uses actual future N_i. Retrospective diagnostic only — "
                        "not a deployable prediction or formal error lower bound."
                    ),
                }
            )
    return {"cells": cells, "proxies": proxies}
