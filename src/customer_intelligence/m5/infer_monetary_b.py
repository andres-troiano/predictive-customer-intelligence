"""Held-out monetary inference inventory from frozen M5.A artifacts."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m3_corrected.ordering import sort_customers_canonical
from customer_intelligence.m4.conditional_gbr import marginalize_s2a, marginalize_s2b
from customer_intelligence.m4.gbr import predict_gb
from customer_intelligence.m4.io_util import write_json, write_parquet
from customer_intelligence.m4.metrics import project_nonnegative
from customer_intelligence.m4.renewal import build_schedule_frame, residual_max_day, s1_predict
from customer_intelligence.m4.ridge import predict_ridge
from customer_intelligence.m4.scenarios import s2a_weights_from_S, s2b_weights_from_S, verify_s2b_weights
from customer_intelligence.m5.config import load_json
from customer_intelligence.m5.config_b import M5BConfig
from customer_intelligence.m5.heldout_data import slice_pop
from customer_intelligence.m5.infer_survival_b import load_survival_matrix
from customer_intelligence.m5.refit_frozen import predict_twopart


def _pred_frame(
    base: pd.DataFrame,
    *,
    model_id: str,
    population: str,
    horizon: str,
    raw: np.ndarray | None,
    scored: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "msno": base["msno"].astype(str).to_numpy(),
            "landmark_days": base["landmark_days"].to_numpy(dtype=int),
            "model_id": model_id,
            "population": population,
            "horizon": horizon,
            "prediction_scored": scored.astype(np.float64),
            "observed_payments_ntd": base["observed_payments_ntd"].to_numpy(dtype=float),
            "in_R": base["survival_risk_set_eligible"].astype(bool).to_numpy(),
            "in_S": base["structured_comparator_eligible"].astype(bool).to_numpy(),
        }
    )
    if raw is not None:
        out["prediction_raw"] = raw.astype(np.float64)
    else:
        out["prediction_raw"] = scored.astype(np.float64)
    out["total_value_hat"] = out["observed_payments_ntd"] + out["prediction_scored"]
    if extra:
        for k, v in extra.items():
            out[k] = v
    return out


def run_heldout_monetary_inference(cfg: M5BConfig, df: pd.DataFrame) -> dict[str, Any]:
    interim = cfg.interim_dir
    art = cfg.artifacts_dir
    m5a = cfg.path("m5_a_interim")
    baselines = load_json(cfg.path("m5_a_artifacts") / "historical_baselines.json")
    inventory: dict[str, Any] = {"landmarks": {}}

    for L in cfg.landmarks_days:
        print(f"m5.b monetary: L{L}", flush=True)
        f = slice_pop(df, landmark=L, population="F").sort_values("msno", kind="mergesort").reset_index(drop=True)
        r = slice_pop(df, landmark=L, population="R")
        r = sort_customers_canonical(r)
        s = slice_pop(df, landmark=L, population="S").sort_values("msno", kind="mergesort").reset_index(drop=True)
        means = baselines["landmarks"][str(L)]["means"]
        D = residual_max_day(L)
        saved: list[str] = []

        def save(name: str, frame: pd.DataFrame) -> str:
            path = interim / f"pred_L{L}_{name}.parquet"
            write_parquet(path, frame)
            saved.append(str(path.relative_to(cfg.repo_root)))
            return str(path.relative_to(cfg.repo_root))

        # --- Baselines ---
        for mid, key, pop, frame in [
            ("B0", "B0", "F", f),
            ("B0-R", "B0_R", "R", r),
            ("B0-S", "B0_S", "S", s),
            ("B0-150", "B0_150", "S", s),
        ]:
            horizon = "H150" if mid == "B0-150" else "H180"
            mu = float(means[key])
            pred = np.full(len(frame), mu, dtype=float)
            save(
                mid.replace("-", "_"),
                _pred_frame(frame, model_id=mid, population=pop, horizon=horizon, raw=pred, scored=pred),
            )

        # --- D1 / D2 / D3 on F ---
        ridge_prep = joblib.load(m5a / f"ridge_prep_L{L}.joblib")
        ridge_model = joblib.load(m5a / f"ridge_model_L{L}.joblib")
        raw_d1 = predict_ridge(ridge_model, ridge_prep, f)
        save("D1", _pred_frame(f, model_id="D1", population="F", horizon="H180", raw=raw_d1, scored=project_nonnegative(raw_d1)))

        gb_prep = joblib.load(m5a / f"gb_prep_L{L}.joblib")
        gb_model = joblib.load(m5a / f"gb_model_L{L}.joblib")
        raw_d2 = predict_gb(gb_model, gb_prep, f)
        scored_d2 = project_nonnegative(raw_d2)
        save("D2", _pred_frame(f, model_id="D2", population="F", horizon="H180", raw=raw_d2, scored=scored_d2))

        clf = joblib.load(m5a / f"d3_clf_L{L}.joblib")
        reg = joblib.load(m5a / f"d3_reg_L{L}.joblib")
        clf_prep = joblib.load(m5a / f"d3_clf_prep_L{L}.joblib")
        reg_prep = joblib.load(m5a / f"d3_reg_prep_L{L}.joblib")
        tp = predict_twopart(clf, reg, clf_prep, reg_prep, f)
        save(
            "D3",
            _pred_frame(
                f,
                model_id="D3",
                population="F",
                horizon="H180",
                raw=tp["q"] * tp["m_raw"],
                scored=tp["yhat"],
                extra={
                    "q_hat": tp["q"],
                    "m_raw": tp["m_raw"],
                    "m_pos": tp["m_pos"],
                },
            ),
        )

        # D2 also on R (F-trained, no refit)
        raw_d2_on_r = predict_gb(gb_model, gb_prep, r)
        save(
            "D2_on_R",
            _pred_frame(
                r,
                model_id="D2_on_R",
                population="R",
                horizon="H180",
                raw=raw_d2_on_r,
                scored=project_nonnegative(raw_d2_on_r),
            ),
        )

        # --- D2-R ---
        d2r_prep = joblib.load(m5a / f"d2r_prep_L{L}.joblib")
        d2r_model = joblib.load(m5a / f"d2r_model_L{L}.joblib")
        raw_d2r = predict_gb(d2r_model, d2r_prep, r)
        save(
            "D2R",
            _pred_frame(
                r,
                model_id="D2-R",
                population="R",
                horizon="H180",
                raw=raw_d2r,
                scored=project_nonnegative(raw_d2r),
            ),
        )

        # --- Survival sources for S2 ---
        S_by = {
            "full": load_survival_matrix(cfg, landmark=L, source="full", n_customers=len(r)),
            "temporal": load_survival_matrix(cfg, landmark=L, source="temporal", n_customers=len(r)),
            "km": load_survival_matrix(cfg, landmark=L, source="km", n_customers=len(r)),
        }
        # Key alignment: R must match survival key order
        keys = pd.read_parquet(cfg.interim_dir / "survival" / f"R_keys_L{L}.parquet")
        if not (keys["msno"].astype(str).to_numpy() == r["msno"].astype(str).to_numpy()).all():
            raise RuntimeError(f"R msno order mismatch vs survival keys L{L}")

        s2a_model = joblib.load(m5a / f"s2a_model_L{L}.joblib")
        s2a_prep = joblib.load(m5a / f"s2a_prep_L{L}.joblib")
        s2b_model = joblib.load(m5a / f"s2b_model_L{L}.joblib")
        s2b_prep = joblib.load(m5a / f"s2b_prep_L{L}.joblib")

        hybrid_s2a_full = None
        hybrid_s2b_full = None

        km_curve_1d = np.load(cfg.interim_dir / "survival" / f"km_curve_L{L}.npy")
        for source, S in S_by.items():
            src_label = {"full": "Full", "temporal": "Temporal", "km": "KM"}[source]
            # S2a — never uses realized scenarios; same fitted regressor across sources
            m_a = marginalize_s2a(
                s2a_model,
                s2a_prep,
                r,
                None if source == "km" else S,
                km_curve=km_curve_1d if source == "km" else None,
            )
            # Scenario probs
            p0 = 1.0 - m_a["sD"]
            p1 = m_a["sD"]
            if not np.allclose(p0 + p1, 1.0, atol=1e-10):
                raise RuntimeError(f"S2a probs do not sum to 1 for {source} L{L}")
            # Verify against S terminal
            if source != "km":
                if not np.allclose(m_a["sD"], S[:, D], atol=1e-10):
                    raise RuntimeError(f"S2a sD mismatch vs S(D) {source} L{L}")
            frame_a = _pred_frame(
                r,
                model_id=f"S2a-{src_label}",
                population="R",
                horizon="H180",
                raw=m_a["yhat"],
                scored=m_a["yhat"],
                extra={
                    "m0": m_a["m0"],
                    "m1": m_a["m1"],
                    "p_Z0": p0,
                    "p_Z1": p1,
                    "sD": m_a["sD"],
                    "survival_source": np.array([src_label] * len(r)),
                },
            )
            save(f"S2a_{src_label}", frame_a)
            if source == "full":
                hybrid_s2a_full = m_a["yhat"]

            # S2b
            m_b = marginalize_s2b(
                s2b_model,
                s2b_prep,
                r,
                None if source == "km" else S,
                km_curve=km_curve_1d if source == "km" else None,
            )
            K = m_b["pi"].shape[1]
            for i in range(0, len(r), max(1, len(r) // 50)):
                ref = km_curve_1d if source == "km" else S[i]
                chk = verify_s2b_weights(m_b["pi"][i], ref, L)
                if not chk["ok"]:
                    raise RuntimeError(f"S2b weight integrity failed L{L} {source} row {i}")
            # Full-pass nonnegativity / sum check (vectorized)
            if (m_b["pi"] < -1e-12).any() or not np.allclose(m_b["pi"].sum(axis=1), 1.0, atol=1e-8):
                raise RuntimeError(f"S2b pi integrity failed globally L{L} {source}")
            extra_b = {
                "survival_source": np.array([src_label] * len(r)),
                "yhat": m_b["yhat"],
            }
            for k in range(K):
                extra_b[f"m_k{k+1}"] = m_b["m_k"][:, k]
                extra_b[f"pi_k{k+1}"] = m_b["pi"][:, k]
            frame_b = _pred_frame(
                r,
                model_id=f"S2b-{src_label}",
                population="R",
                horizon="H180",
                raw=m_b["yhat"],
                scored=m_b["yhat"],
                extra=extra_b,
            )
            save(f"S2b_{src_label}", frame_b)
            if source == "full":
                hybrid_s2b_full = m_b["yhat"]

        # --- Hybrids on F: S2 on R, D2 on F\\R ---
        # Map R predictions onto F order
        r_idx = {m: i for i, m in enumerate(r["msno"].astype(str))}
        for hybrid_id, s2_yhat in (("Hybrid-S2a", hybrid_s2a_full), ("Hybrid-S2b", hybrid_s2b_full)):
            assert s2_yhat is not None
            hybrid = scored_d2.copy()
            route_s2 = np.zeros(len(f), dtype=bool)
            for i, msno in enumerate(f["msno"].astype(str)):
                if msno in r_idx:
                    hybrid[i] = s2_yhat[r_idx[msno]]
                    route_s2[i] = True
            # Verify routing identity
            if not bool(route_s2.sum() == len(r)):
                raise RuntimeError(f"Hybrid routing count mismatch L{L}")
            if not np.allclose(hybrid[~route_s2], scored_d2[~route_s2]):
                raise RuntimeError(f"Hybrid non-R must equal D2 L{L}")
            save(
                hybrid_id.replace("-", "_"),
                _pred_frame(
                    f,
                    model_id=hybrid_id,
                    population="F",
                    horizon="H180",
                    raw=hybrid,
                    scored=hybrid,
                    extra={"route_S2": route_s2, "route_D2": ~route_s2},
                ),
            )

        # --- D2-150 + S1 on S ---
        d2150_prep = joblib.load(m5a / f"d2150_prep_L{L}.joblib")
        d2150_model = joblib.load(m5a / f"d2150_model_L{L}.joblib")
        raw_150 = predict_gb(d2150_model, d2150_prep, s)
        save(
            "D2_150",
            _pred_frame(
                s,
                model_id="D2-150",
                population="S",
                horizon="H150",
                raw=raw_150,
                scored=project_nonnegative(raw_150),
            ),
        )

        if s["last_eligible_payment_amount_ntd"].isna().any():
            raise RuntimeError(f"Missing S1 price proxy on held-out S L{L}")
        if s["remaining_entitlement_days"].isna().any():
            raise RuntimeError(f"Missing remaining_entitlement_days on held-out S L{L}")
        schedule = build_schedule_frame(s)
        write_parquet(interim / f"s1_schedule_L{L}.parquet", schedule)

        # Align S customers to survival matrices for those in R (S ⊆ R)
        # Survival matrices are ordered by R keys; map S into R order indices
        r_pos = {m: i for i, m in enumerate(r["msno"].astype(str))}
        s_pos = np.array([r_pos[m] for m in s["msno"].astype(str)], dtype=int)

        for source, src_label in (("full", "Full"), ("temporal", "Temporal"), ("km", "KM")):
            if source == "km":
                km = np.load(cfg.interim_dir / "survival" / f"km_curve_L{L}.npy")
                pred = s1_predict(schedule, None, km_curve=km, model_id=f"S1-{src_label}")
            else:
                S = S_by[source][s_pos]
                pred = s1_predict(schedule, S, model_id=f"S1-{src_label}")
            # Attach observed payments etc.
            frame = pred.merge(
                s[["msno", "landmark_days", "observed_payments_ntd", "survival_risk_set_eligible", "structured_comparator_eligible"]],
                on=["msno", "landmark_days"],
                how="left",
                validate="one_to_one",
            )
            frame["population"] = "S"
            frame["horizon"] = "H150"
            frame["total_value_hat"] = frame["observed_payments_ntd"].astype(float) + frame["prediction_scored"].astype(float)
            frame["in_R"] = frame["survival_risk_set_eligible"].astype(bool)
            frame["in_S"] = frame["structured_comparator_eligible"].astype(bool)
            frame["survival_source"] = src_label
            save(f"S1_{src_label}", frame)

        # B0-S already saved; also score applicable H180 models on S for subgroup readiness
        # (D2/D3/D1 restricted to S rows from F predictions)
        for name, mid in (("D1_on_S", "D1"), ("D2_on_S", "D2"), ("D3_on_S", "D3")):
            src = pd.read_parquet(interim / f"pred_L{L}_{mid}.parquet")
            sub = src.merge(s[["msno", "landmark_days"]], on=["msno", "landmark_days"], how="inner")
            sub["population"] = "S"
            sub["model_id"] = f"{mid}_on_S"
            save(name, sub)

        inventory["landmarks"][str(L)] = {
            "n_F": int(len(f)),
            "n_R": int(len(r)),
            "n_S": int(len(s)),
            "files": saved,
            "models": [
                "B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b",
                "B0-R", "D2-R", "D2_on_R",
                "S2a-Full", "S2a-Temporal", "S2a-KM",
                "S2b-Full", "S2b-Temporal", "S2b-KM",
                "B0-S", "D1_on_S", "D2_on_S", "D3_on_S",
                "B0-150", "D2-150", "S1-Full", "S1-Temporal", "S1-KM",
            ],
        }

    write_json(art / "monetary_inference_summary.json", inventory)
    return inventory
