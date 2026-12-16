"""Outcome-independent integrity and deterministic replay for M5.B."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m4.gbr import predict_gb
from customer_intelligence.m4.metrics import project_nonnegative
from customer_intelligence.m4.ridge import predict_ridge
from customer_intelligence.m5.config_b import M5BConfig
from customer_intelligence.m5.heldout_contract import FORBIDDEN_OUTCOME_COLUMNS, assert_no_forbidden_columns
from customer_intelligence.m5.heldout_data import slice_pop, stable_replay_sample


REQUIRED_PRED_STEMS = [
    "B0", "D1", "D2", "D3", "Hybrid_S2a", "Hybrid_S2b",
    "B0_R", "D2R", "D2_on_R",
    "S2a_Full", "S2a_Temporal", "S2a_KM",
    "S2b_Full", "S2b_Temporal", "S2b_KM",
    "B0_S", "D1_on_S", "D2_on_S", "D3_on_S",
    "B0_150", "D2_150", "S1_Full", "S1_Temporal", "S1_KM",
]


def run_integrity_b(cfg: M5BConfig, df: pd.DataFrame) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    interim = cfg.interim_dir
    m5a = cfg.path("m5_a_interim")
    atol = float(cfg.raw["numerical_tolerances"]["prediction_atol"])

    for L in cfg.landmarks_days:
        # Completeness
        missing = []
        for stem in REQUIRED_PRED_STEMS:
            p = interim / f"pred_L{L}_{stem}.parquet"
            if not p.exists():
                missing.append(stem)
        checks.append({"name": f"prediction_inventory_L{L}", "ok": not missing, "missing": missing})

        # Forbidden columns in outputs
        bad_cols = []
        for stem in REQUIRED_PRED_STEMS:
            p = interim / f"pred_L{L}_{stem}.parquet"
            if not p.exists():
                continue
            cols = list(pd.read_parquet(p).columns)
            hit = sorted(set(cols) & set(FORBIDDEN_OUTCOME_COLUMNS))
            if hit:
                bad_cols.append({stem: hit})
        checks.append({"name": f"no_outcome_cols_in_preds_L{L}", "ok": not bad_cols, "hits": bad_cols})

        # Key uniqueness / coverage
        f = slice_pop(df, landmark=L, population="F")
        d2 = pd.read_parquet(interim / f"pred_L{L}_D2.parquet")
        checks.append(
            {
                "name": f"D2_coverage_F_L{L}",
                "ok": int(len(d2)) == int(len(f))
                and int(d2.duplicated(["msno", "landmark_days"]).sum()) == 0,
                "n_pred": int(len(d2)),
                "n_F": int(len(f)),
            }
        )

        # Historical baseline constancy
        b0 = pd.read_parquet(interim / f"pred_L{L}_B0.parquet")
        checks.append(
            {
                "name": f"B0_constant_L{L}",
                "ok": bool(np.allclose(b0["prediction_scored"], b0["prediction_scored"].iloc[0])),
            }
        )

        # D3 reconstruction
        d3 = pd.read_parquet(interim / f"pred_L{L}_D3.parquet")
        recon = d3["q_hat"].to_numpy() * d3["m_pos"].to_numpy()
        checks.append(
            {
                "name": f"D3_product_L{L}",
                "ok": bool(np.allclose(recon, d3["prediction_scored"].to_numpy(), atol=atol)),
                "max_abs_diff": float(np.max(np.abs(recon - d3["prediction_scored"].to_numpy()))),
            }
        )

        # S2a marginalization
        s2a = pd.read_parquet(interim / f"pred_L{L}_S2a_Full.parquet")
        yhat = s2a["p_Z1"] * s2a["m1"] + s2a["p_Z0"] * s2a["m0"]
        checks.append(
            {
                "name": f"S2a_Full_marginal_L{L}",
                "ok": bool(np.allclose(yhat, s2a["prediction_scored"], atol=atol))
                and bool(np.allclose(s2a["p_Z0"] + s2a["p_Z1"], 1.0, atol=1e-10)),
            }
        )

        # Hybrid routing
        hy = pd.read_parquet(interim / f"pred_L{L}_Hybrid_S2a.parquet")
        d2p = d2.set_index("msno")["prediction_scored"]
        s2p = s2a.set_index("msno")["prediction_scored"]
        route_ok = True
        for _, row in hy.iterrows():
            m = str(row["msno"])
            if bool(row["route_S2"]):
                if abs(float(row["prediction_scored"]) - float(s2p.loc[m])) > atol:
                    route_ok = False
                    break
            else:
                if abs(float(row["prediction_scored"]) - float(d2p.loc[m])) > atol:
                    route_ok = False
                    break
        checks.append({"name": f"Hybrid_S2a_routing_L{L}", "ok": route_ok})

        # Survival shapes
        S = np.load(interim / "survival" / f"survival_L{L}_full.npy")
        r = slice_pop(df, landmark=L, population="R")
        D = 150 - L
        checks.append(
            {
                "name": f"survival_shape_L{L}",
                "ok": S.shape == (len(r), D + 1),
                "shape": list(S.shape),
            }
        )

        # Raw vs projected consistency for D2
        raw = d2["prediction_raw"].to_numpy()
        scored = d2["prediction_scored"].to_numpy()
        checks.append(
            {
                "name": f"D2_projection_L{L}",
                "ok": bool(np.allclose(project_nonnegative(raw), scored, atol=atol)),
            }
        )

        # total_value = observed + remaining pred
        tot = d2["observed_payments_ntd"].to_numpy() + d2["prediction_scored"].to_numpy()
        checks.append(
            {
                "name": f"total_value_recon_L{L}",
                "ok": bool(np.allclose(tot, d2["total_value_hat"].to_numpy(), atol=atol)),
            }
        )

        # H150/H180 separation in schemas
        d2150 = pd.read_parquet(interim / f"pred_L{L}_D2_150.parquet")
        checks.append(
            {
                "name": f"H150_horizon_tag_L{L}",
                "ok": set(d2150["horizon"].unique()) == {"H150"}
                and set(d2["horizon"].unique()) == {"H180"},
            }
        )

    # Forbidden columns never entered input frame
    assert_no_forbidden_columns(df.columns, context="held-out inference frame")
    checks.append({"name": "input_frame_no_forbidden", "ok": True})

    # Deterministic replay on stable sample (fresh load of artifacts)
    L = 30
    f = slice_pop(df, landmark=L, population="F")
    sample = stable_replay_sample(
        f,
        size=int(cfg.raw["replay_sample_size"]),
        hash_mod=int(cfg.raw["replay_hash_mod"]),
    )
    ridge_prep = joblib.load(m5a / f"ridge_prep_L{L}.joblib")
    ridge_model = joblib.load(m5a / f"ridge_model_L{L}.joblib")
    gb_prep = joblib.load(m5a / f"gb_prep_L{L}.joblib")
    gb_model = joblib.load(m5a / f"gb_model_L{L}.joblib")
    replay_d1 = predict_ridge(ridge_model, ridge_prep, sample)
    replay_d2 = predict_gb(gb_model, gb_prep, sample)
    saved = pd.read_parquet(interim / f"pred_L{L}_D1.parquet")
    saved_d2 = pd.read_parquet(interim / f"pred_L{L}_D2.parquet")
    m = sample[["msno"]].merge(saved[["msno", "prediction_raw"]], on="msno", how="left")
    m2 = sample[["msno"]].merge(saved_d2[["msno", "prediction_raw"]], on="msno", how="left")
    d1_diff = float(np.max(np.abs(replay_d1 - m["prediction_raw"].to_numpy())))
    d2_diff = float(np.max(np.abs(replay_d2 - m2["prediction_raw"].to_numpy())))
    # Row-order invariance
    rev = sample.iloc[::-1].reset_index(drop=True)
    rev_pred = predict_ridge(ridge_model, ridge_prep, rev)
    aligned = rev.assign(pred=rev_pred).set_index("msno").loc[sample["msno"].astype(str)]["pred"].to_numpy()
    order_ok = bool(np.allclose(aligned, replay_d1, atol=atol))
    checks.append(
        {
            "name": "replay_D1_D2_sample",
            "ok": d1_diff <= atol and d2_diff <= atol and order_ok,
            "max_abs_diff_D1": d1_diff,
            "max_abs_diff_D2": d2_diff,
            "row_order_invariant": order_ok,
            "n_sample": int(len(sample)),
        }
    )

    # Batch invariance: two chunks vs full for D2 sample
    mid = len(sample) // 2
    p_a = predict_gb(gb_model, gb_prep, sample.iloc[:mid])
    p_b = predict_gb(gb_model, gb_prep, sample.iloc[mid:])
    p_all = predict_gb(gb_model, gb_prep, sample)
    checks.append(
        {
            "name": "batch_invariance_D2",
            "ok": bool(np.allclose(np.concatenate([p_a, p_b]), p_all, atol=atol)),
        }
    )

    ok = all(c["ok"] for c in checks)
    return {
        "ok": ok,
        "checks": checks,
        "n_checks": len(checks),
        "n_failed": sum(not c["ok"] for c in checks),
        "failed": [c for c in checks if not c["ok"]],
    }
