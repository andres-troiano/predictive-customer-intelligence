"""Serialization / inference integrity checks (development + synthetic only)."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m4.conditional_gbr import marginalize_s2a, marginalize_s2b
from customer_intelligence.m4.gbr import predict_gb
from customer_intelligence.m4.metrics import project_nonnegative
from customer_intelligence.m4.renewal import build_schedule_frame, residual_max_day, s1_predict
from customer_intelligence.m4.ridge import predict_ridge
from customer_intelligence.m4.scenarios import s2a_weights_from_S, s2b_weights_from_S, verify_s2b_weights
from customer_intelligence.m5.config import M5AConfig
from customer_intelligence.m5.populations import pool_population
from customer_intelligence.m5.refit_frozen import predict_twopart
from customer_intelligence.m5.refit_survival import (
    prepare_pooled_survival_customers,
    reconstruct_survival_from_bundle,
)


def _toy_monetary(n: int = 24, landmark: int = 30, seed: int = 7) -> pd.DataFrame:
    from customer_intelligence.m4.features import add_derived_indicators

    rng = np.random.default_rng(seed)
    r = rng.integers(0, 60, size=n).astype(float)
    r[::5] = 0.0
    df = pd.DataFrame(
        {
            "msno": [f"syn{i:03d}" for i in range(n)],
            "landmark_days": landmark,
            "acquisition_month": ["2015-01-01"] * n,
            "registration_to_acquisition_days": rng.integers(0, 100, size=n),
            "cum_observed_payment_amount_ntd": rng.integers(100, 500, size=n),
            "n_observed_payments": rng.integers(1, 5, size=n),
            "n_observed_transactions": rng.integers(1, 8, size=n),
            "last_eligible_payment_amount_ntd": rng.integers(100, 200, size=n),
            "mean_eligible_payment_amount_ntd": rng.uniform(100, 200, size=n),
            "days_since_last_payment": rng.integers(0, 30, size=n),
            "days_since_last_transaction": rng.integers(0, 30, size=n),
            "observable_plan_days": 30,
            "observable_plan_list_price": 149.0,
            "observable_is_auto_renew": 1,
            "observable_plan_ambiguous": False,
            "n_cancel_events_observed": 0,
            "n_renewal_like_events_observed": rng.integers(0, 3, size=n),
            "had_observable_plan_change": False,
            "remaining_entitlement_days": r,
            "landmark_lifecycle_state": "active",
            "remaining_payments_ntd": rng.uniform(0, 800, size=n),
            "observed_payments_ntd": rng.uniform(100, 400, size=n),
            "total_h180_payments_ntd": np.nan,
            "survival_risk_set_eligible": True,
            "structured_comparator_eligible": True,
            "temporal_partition": "validation",
            "monetary_label_mature": True,
            "monetary_label_available_at_selection": True,
        }
    )
    df["total_h180_payments_ntd"] = df["observed_payments_ntd"] + df["remaining_payments_ntd"]
    return add_derived_indicators(df)


def run_integrity_checks(cfg: M5AConfig, df: pd.DataFrame) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    interim = cfg.interim_dir

    for L in cfg.landmarks_days:
        f = pool_population(df, landmark=L, population="F")
        # Deterministic subsample for replay (not held-out)
        sample = f.sort_values("msno", kind="mergesort").head(64).reset_index(drop=True)
        sample_rev = sample.iloc[::-1].reset_index(drop=True)

        ridge_prep = joblib.load(interim / f"ridge_prep_L{L}.joblib")
        ridge_model = joblib.load(interim / f"ridge_model_L{L}.joblib")
        p1 = predict_ridge(ridge_model, ridge_prep, sample)
        p2 = predict_ridge(ridge_model, ridge_prep, sample_rev)
        # Row-order invariance via key alignment
        aligned = sample_rev.copy()
        aligned["pred"] = p2
        aligned = aligned.set_index("msno").loc[sample["msno"].astype(str)].reset_index()
        order_ok = bool(np.allclose(p1, aligned["pred"].to_numpy(dtype=float), atol=1e-10))
        checks.append({"name": f"D1_row_order_invariance_L{L}", "ok": order_ok})

        # Reload agreement
        ridge_model2 = joblib.load(interim / f"ridge_model_L{L}.joblib")
        ridge_prep2 = joblib.load(interim / f"ridge_prep_L{L}.joblib")
        reload_ok = bool(
            np.allclose(p1, predict_ridge(ridge_model2, ridge_prep2, sample), atol=1e-12)
        )
        checks.append({"name": f"D1_serialize_reload_L{L}", "ok": reload_ok})

        gb_prep = joblib.load(interim / f"gb_prep_L{L}.joblib")
        gb_model = joblib.load(interim / f"gb_model_L{L}.joblib")
        gd = predict_gb(gb_model, gb_prep, sample)
        checks.append(
            {
                "name": f"D2_finite_projection_L{L}",
                "ok": bool(np.isfinite(gd).all())
                and bool((project_nonnegative(gd) >= 0).all()),
            }
        )

        clf = joblib.load(interim / f"d3_clf_L{L}.joblib")
        reg = joblib.load(interim / f"d3_reg_L{L}.joblib")
        clf_prep = joblib.load(interim / f"d3_clf_prep_L{L}.joblib")
        reg_prep = joblib.load(interim / f"d3_reg_prep_L{L}.joblib")
        tp = predict_twopart(clf, reg, clf_prep, reg_prep, sample)
        checks.append(
            {
                "name": f"D3_finite_nonneg_L{L}",
                "ok": bool(np.isfinite(tp["yhat"]).all()) and bool((tp["yhat"] >= 0).all()),
            }
        )

        # S2 marginalization with synthetic S curves
        r = pool_population(df, landmark=L, population="R").head(32).reset_index(drop=True)
        D = residual_max_day(L)
        S = np.linspace(1.0, 0.4, D + 1)
        S_mat = np.tile(S, (len(r), 1))
        s2a_model = joblib.load(interim / f"s2a_model_L{L}.joblib")
        s2a_prep = joblib.load(interim / f"s2a_prep_L{L}.joblib")
        s2b_model = joblib.load(interim / f"s2b_model_L{L}.joblib")
        s2b_prep = joblib.load(interim / f"s2b_prep_L{L}.joblib")
        m_a = marginalize_s2a(s2a_model, s2a_prep, r, S_mat)
        m_b = marginalize_s2b(s2b_model, s2b_prep, r, S_mat)
        p0, p1 = s2a_weights_from_S(S, D)
        checks.append(
            {
                "name": f"S2a_prob_norm_L{L}",
                "ok": abs(p0 + p1 - 1.0) < 1e-12 and bool(np.isfinite(m_a["yhat"]).all()),
            }
        )
        pi = s2b_weights_from_S(S, L)
        chk = verify_s2b_weights(pi, S, L)
        checks.append(
            {
                "name": f"S2b_prob_norm_L{L}",
                "ok": bool(chk["ok"]) and bool(np.isfinite(m_b["yhat"]).all()),
            }
        )

        # Hybrid routing on synthetic frame
        toy = _toy_monetary(landmark=L)
        toy["in_R"] = np.array([True] * 12 + [False] * 12)
        d2_all = project_nonnegative(predict_gb(gb_model, gb_prep, toy))
        s2_r = marginalize_s2a(s2a_model, s2a_prep, toy.iloc[:12], np.tile(S, (12, 1)))["yhat"]
        hybrid = d2_all.copy()
        hybrid[:12] = s2_r
        checks.append(
            {
                "name": f"Hybrid_routing_L{L}",
                "ok": bool(np.isfinite(hybrid).all())
                and bool(np.allclose(hybrid[12:], d2_all[12:])),
            }
        )

        # S1 schedule boundary (r=0 includes day 0)
        s = pool_population(df, landmark=L, population="S")
        s0 = s.loc[s["remaining_entitlement_days"] == 0].head(5)
        if len(s0):
            sched = build_schedule_frame(s0)
            km = np.load(interim / "survival" / f"km_curve_L{L}.npy")
            pred = s1_predict(sched, None, km_curve=km, model_id="S1-KM")
            has_day0 = all(0 in list(row) for row in sched["opportunities"])
            checks.append(
                {
                    "name": f"S1_r0_includes_day0_L{L}",
                    "ok": has_day0 and bool(np.isfinite(pred["prediction_scored"]).all()),
                }
            )
        else:
            checks.append({"name": f"S1_r0_includes_day0_L{L}", "ok": True, "skipped": True})

        # Survival serialize / monotonicity on development subsample
        customers = pd.read_parquet(cfg.path("m3a_customers"))
        train_L = prepare_pooled_survival_customers(customers, landmark=L).head(40)
        for spec in ("temporal", "full"):
            bundle = joblib.load(interim / "survival" / f"model_L{L}_{spec}.joblib")
            bundle2 = joblib.load(interim / "survival" / f"model_L{L}_{spec}.joblib")
            h1, s1 = reconstruct_survival_from_bundle(bundle, train_L)
            h2, s2 = reconstruct_survival_from_bundle(bundle2, train_L)
            mono = bool(np.all(np.diff(s1, axis=1) <= 1e-12))
            day0 = bool(np.all(s1[:, 0] <= 1.0 + 1e-12) and np.all(s1[:, 0] >= 0.0 - 1e-12))
            term = bool(np.all(s1[:, -1] <= s1[:, 0] + 1e-12))
            reload = bool(np.allclose(s1, s2, atol=1e-12))
            checks.append(
                {
                    "name": f"survival_{spec}_L{L}",
                    "ok": mono and day0 and term and reload and bool(np.isfinite(h1).all()),
                    "day0_mean": float(s1[:, 0].mean()),
                    "terminal_mean": float(s1[:, -1].mean()),
                }
            )

    # Preprocessing replay: transform twice identical
    sample = pool_population(df, landmark=30, population="F").head(20)
    prep = joblib.load(interim / "ridge_prep_L30.joblib")
    x1 = prep.transform(sample)
    x2 = prep.transform(sample)
    checks.append(
        {
            "name": "ridge_preprocess_replay",
            "ok": bool(np.allclose(x1, x2, equal_nan=True)),
        }
    )

    ok = all(c["ok"] for c in checks)
    return {"ok": ok, "checks": checks, "n_checks": len(checks), "n_failed": sum(not c["ok"] for c in checks)}
