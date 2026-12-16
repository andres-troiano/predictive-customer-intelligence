"""Independent outcome-blind replay of frozen M5.B predictions (fresh process).

Run as ``python -m customer_intelligence.m5.replay_c --out <path>``. Loads only
allowlisted point-in-time held-out columns, rescores a SHA-256-ordered customer
sample from the serialized M5.A artifacts, and compares against the frozen
M5.B prediction files by ``(msno, landmark_days)``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m4.conditional_gbr import marginalize_s2a, marginalize_s2b
from customer_intelligence.m4.gbr import predict_gb
from customer_intelligence.m4.metrics import project_nonnegative
from customer_intelligence.m4.renewal import build_schedule_frame, residual_max_day, s1_predict
from customer_intelligence.m4.ridge import predict_ridge
from customer_intelligence.m5.common_c import pred_path, stable_sample, write_json
from customer_intelligence.m5.config_b import load_m5_b_config
from customer_intelligence.m5.config_c import M5CConfig, load_m5_c_config
from customer_intelligence.m5.heldout_contract import assert_only_allowed_columns
from customer_intelligence.m5.heldout_data import connect, load_heldout_landmarks_blind, slice_pop
from customer_intelligence.m5.refit_frozen import predict_twopart
from customer_intelligence.m5.refit_survival import reconstruct_survival_from_bundle


def _frozen_rows(path: Path, msno: pd.Series, landmark: int) -> pd.DataFrame:
    fr = pd.read_parquet(path)
    fr["msno"] = fr["msno"].astype(str)
    if fr.duplicated(["msno", "landmark_days"]).any():
        raise RuntimeError(f"duplicate keys in {path}")
    if not (fr["landmark_days"] == landmark).all():
        raise RuntimeError(f"landmark mismatch in {path}")
    idx = fr.set_index("msno").reindex(msno.astype(str).to_numpy())
    if idx.index.isna().any() or idx["landmark_days"].isna().any():
        raise RuntimeError(f"sample keys missing from {path}")
    return idx.reset_index()


def _cmp(name: str, L: int, pop: str, replay: np.ndarray, frozen: np.ndarray, atol: float) -> dict[str, Any]:
    a = np.asarray(replay, dtype=float)
    b = np.asarray(frozen, dtype=float)
    if a.shape != b.shape:
        return {"name": name, "landmark": L, "population": pop, "ok": False, "error": f"shape {a.shape} vs {b.shape}"}
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    return {
        "name": name,
        "landmark": L,
        "population": pop,
        "n_customers": int(a.shape[0]) if a.ndim else 1,
        "n_values": int(a.size),
        "max_abs_diff": diff,
        "atol": atol,
        "ok": bool(np.isfinite(a).all() and diff <= atol),
    }


def run_replay(cfg: M5CConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cfg_b = load_m5_b_config(repo_root=cfg.repo_root)
    con = connect(cfg_b)
    df, meta = load_heldout_landmarks_blind(cfg_b, con)
    con.close()
    derived = {"expire_equals_landmark", "entitlement_covers_h180", "entitlement_covers_h150", "observable_plan_is_30"}
    assert_only_allowed_columns([c for c in df.columns if c not in derived], context="replay input")

    m5a = cfg.path("m5_a_interim")
    ib = cfg.path("m5_b_interim")
    size = int(cfg.raw["replay_sample_size"])
    salt = str(cfg.raw["replay_sample_salt"])
    atol = float(cfg.raw["numerical_tolerances"]["prediction_atol"])
    checks: list[dict[str, Any]] = []
    samples: dict[str, Any] = {}

    for L in cfg.landmarks_days:
        D = residual_max_day(L)
        f = slice_pop(df, landmark=L, population="F")
        r = slice_pop(df, landmark=L, population="R")
        s = slice_pop(df, landmark=L, population="S")
        fs = stable_sample(f, size=size, salt=f"{salt}|L{L}|F")
        rs = stable_sample(r, size=size, salt=f"{salt}|L{L}|R")
        ss = stable_sample(s, size=size, salt=f"{salt}|L{L}|S")
        samples[str(L)] = {
            "F": fs["msno"].tolist(),
            "R": rs["msno"].tolist(),
            "S": ss["msno"].tolist(),
            "F_sample_in_R": int(fs["survival_risk_set_eligible"].astype(bool).sum()),
        }

        def fz(stem: str, frame: pd.DataFrame) -> pd.DataFrame:
            return _frozen_rows(pred_path(ib, L, stem), frame["msno"], L)

        # --- F: D1 / D2 / D3 ---
        ridge_prep = joblib.load(m5a / f"ridge_prep_L{L}.joblib")
        ridge_model = joblib.load(m5a / f"ridge_model_L{L}.joblib")
        d1 = predict_ridge(ridge_model, ridge_prep, fs)
        z = fz("D1", fs)
        checks.append(_cmp("D1_raw", L, "F", d1, z["prediction_raw"], atol))
        checks.append(_cmp("D1_scored", L, "F", project_nonnegative(d1), z["prediction_scored"], atol))

        gb_prep = joblib.load(m5a / f"gb_prep_L{L}.joblib")
        gb_model = joblib.load(m5a / f"gb_model_L{L}.joblib")
        d2 = predict_gb(gb_model, gb_prep, fs)
        z = fz("D2", fs)
        checks.append(_cmp("D2_raw", L, "F", d2, z["prediction_raw"], atol))
        checks.append(_cmp("D2_scored", L, "F", project_nonnegative(d2), z["prediction_scored"], atol))
        half = len(fs) // 2
        d2_split = np.concatenate(
            [predict_gb(gb_model, gb_prep, fs.iloc[:half]), predict_gb(gb_model, gb_prep, fs.iloc[half:])]
        )
        checks.append(_cmp("D2_batch_invariance", L, "F", d2_split, d2, atol))

        tp = predict_twopart(
            joblib.load(m5a / f"d3_clf_L{L}.joblib"),
            joblib.load(m5a / f"d3_reg_L{L}.joblib"),
            joblib.load(m5a / f"d3_clf_prep_L{L}.joblib"),
            joblib.load(m5a / f"d3_reg_prep_L{L}.joblib"),
            fs,
        )
        z = fz("D3", fs)
        checks.append(_cmp("D3_occurrence_q", L, "F", tp["q"], z["q_hat"], atol))
        checks.append(_cmp("D3_amount_m_raw", L, "F", tp["m_raw"], z["m_raw"], atol))
        checks.append(_cmp("D3_amount_m_pos", L, "F", tp["m_pos"], z["m_pos"], atol))
        checks.append(_cmp("D3_raw", L, "F", tp["q"] * tp["m_raw"], z["prediction_raw"], atol))
        checks.append(_cmp("D3_scored", L, "F", tp["yhat"], z["prediction_scored"], atol))

        # --- R: D2 on R, D2-R ---
        z = fz("D2_on_R", rs)
        checks.append(_cmp("D2_on_R_raw", L, "R", predict_gb(gb_model, gb_prep, rs), z["prediction_raw"], atol))
        d2r_prep = joblib.load(m5a / f"d2r_prep_L{L}.joblib")
        d2r_model = joblib.load(m5a / f"d2r_model_L{L}.joblib")
        d2r = predict_gb(d2r_model, d2r_prep, rs)
        z = fz("D2R", rs)
        checks.append(_cmp("D2R_raw", L, "R", d2r, z["prediction_raw"], atol))
        checks.append(_cmp("D2R_scored", L, "R", project_nonnegative(d2r), z["prediction_scored"], atol))

        # --- Survival Full / Temporal (frozen matrices are in R_keys order) ---
        keys = pd.read_parquet(ib / "survival" / f"R_keys_L{L}.parquet")
        pos = pd.Series(np.arange(len(keys)), index=keys["msno"].astype(str))
        bundles = {
            spec: joblib.load(m5a / "survival" / f"model_L{L}_{spec}.joblib") for spec in ("full", "temporal")
        }
        km = np.load(m5a / "survival" / f"km_curve_L{L}.npy")
        checks.append(
            _cmp("KM_curve_vs_M5A", L, "R", np.load(ib / "survival" / f"km_curve_L{L}.npy"), km, 0.0)
        )

        def surv(frame: pd.DataFrame, spec: str) -> tuple[np.ndarray, np.ndarray]:
            return reconstruct_survival_from_bundle(bundles[spec], frame.reset_index(drop=True), batch_customers=4000)

        S_rep: dict[str, np.ndarray] = {}
        for spec in ("full", "temporal"):
            h, S = surv(rs, spec)
            S_rep[spec] = S
            p = pos.loc[rs["msno"].astype(str)].to_numpy()
            Hf = np.load(ib / "survival" / f"hazards_L{L}_{spec}.npy", mmap_mode="r")[p]
            Sf = np.load(ib / "survival" / f"survival_L{L}_{spec}.npy", mmap_mode="r")[p]
            checks.append(_cmp(f"survival_{spec}_hazards", L, "R", h, Hf, atol))
            checks.append(_cmp(f"survival_{spec}_curve", L, "R", S, Sf, atol))

        # --- S2a / S2b scenario components and marginals ---
        s2a = (joblib.load(m5a / f"s2a_model_L{L}.joblib"), joblib.load(m5a / f"s2a_prep_L{L}.joblib"))
        s2b = (joblib.load(m5a / f"s2b_model_L{L}.joblib"), joblib.load(m5a / f"s2b_prep_L{L}.joblib"))
        K = 5 if L == 30 else 4
        for source, label in (("full", "Full"), ("temporal", "Temporal"), ("km", "KM")):
            S = None if source == "km" else S_rep[source]
            kmc = km if source == "km" else None
            ma = marginalize_s2a(s2a[0], s2a[1], rs, S, km_curve=kmc)
            z = fz(f"S2a_{label}", rs)
            checks.append(_cmp(f"S2a_{label}_m0", L, "R", ma["m0"], z["m0"], atol))
            checks.append(_cmp(f"S2a_{label}_m1", L, "R", ma["m1"], z["m1"], atol))
            checks.append(_cmp(f"S2a_{label}_sD", L, "R", ma["sD"], z["sD"], atol))
            checks.append(_cmp(f"S2a_{label}_yhat", L, "R", ma["yhat"], z["prediction_scored"], atol))
            mb = marginalize_s2b(s2b[0], s2b[1], rs, S, km_curve=kmc)
            z = fz(f"S2b_{label}", rs)
            checks.append(
                _cmp(f"S2b_{label}_m_k", L, "R", mb["m_k"], z[[f"m_k{k}" for k in range(1, K + 1)]].to_numpy(), atol)
            )
            checks.append(
                _cmp(f"S2b_{label}_pi_k", L, "R", mb["pi"], z[[f"pi_k{k}" for k in range(1, K + 1)]].to_numpy(), atol)
            )
            checks.append(_cmp(f"S2b_{label}_yhat", L, "R", mb["yhat"], z["prediction_scored"], atol))

        # --- Hybrids on the F sample (S2-Full on R members, D2 elsewhere) ---
        in_r = fs["survival_risk_set_eligible"].astype(bool).to_numpy()
        hyb_a = project_nonnegative(d2).copy()
        hyb_b = hyb_a.copy()
        if in_r.any():
            fr_ = fs.loc[in_r].reset_index(drop=True)
            _, S_f = surv(fr_, "full")
            hyb_a[in_r] = marginalize_s2a(s2a[0], s2a[1], fr_, S_f)["yhat"]
            hyb_b[in_r] = marginalize_s2b(s2b[0], s2b[1], fr_, S_f)["yhat"]
        for stem, val in (("Hybrid_S2a", hyb_a), ("Hybrid_S2b", hyb_b)):
            z = fz(stem, fs)
            checks.append(_cmp(f"{stem}_scored", L, "F", val, z["prediction_scored"], atol))
            checks.append(_cmp(f"{stem}_route", L, "F", in_r.astype(float), z["route_S2"].astype(float), 0.0))

        # --- S: D2-150 and S1 (schedule rebuilt from point-in-time features) ---
        d2150 = predict_gb(
            joblib.load(m5a / f"d2150_model_L{L}.joblib"), joblib.load(m5a / f"d2150_prep_L{L}.joblib"), ss
        )
        z = fz("D2_150", ss)
        checks.append(_cmp("D2_150_raw", L, "S", d2150, z["prediction_raw"], atol))
        checks.append(_cmp("D2_150_scored", L, "S", project_nonnegative(d2150), z["prediction_scored"], atol))
        sched = build_schedule_frame(ss.reset_index(drop=True))
        zs = _frozen_rows(ib / f"s1_schedule_L{L}.parquet", ss["msno"], L)
        checks.append(_cmp("S1_schedule_p", L, "S", sched["p"], zs["p"], 0.0))
        checks.append(_cmp("S1_schedule_r", L, "S", sched["r"], zs["r"], 0.0))
        checks.append(_cmp("S1_schedule_n_opportunities", L, "S", sched["n_opportunities"], zs["n_opportunities"], 0.0))
        same_opps = all(
            list(map(int, a)) == list(map(int, b)) for a, b in zip(sched["opportunities"], zs["opportunities"])
        )
        checks.append({"name": "S1_schedule_opportunities", "landmark": L, "population": "S", "ok": bool(same_opps), "n_customers": len(sched)})
        for source, label in (("full", "Full"), ("temporal", "Temporal"), ("km", "KM")):
            if source == "km":
                pred = s1_predict(sched, None, km_curve=km, model_id=f"S1-{label}")
            else:
                _, S_s = surv(ss, source)
                pred = s1_predict(sched, S_s, model_id=f"S1-{label}")
            z = fz(f"S1_{label}", ss)
            checks.append(_cmp(f"S1_{label}_N_hat", L, "S", pred["N_hat"], z["N_hat"], atol))
            checks.append(_cmp(f"S1_{label}_scored", L, "S", pred["prediction_scored"], z["prediction_scored"], atol))
        _ = D

    ok = all(c.get("ok") for c in checks)
    return {
        "ok": ok,
        "process": {"pid": os.getpid(), "parent_pid": os.getppid(), "python": sys.executable, "started_at_utc": started},
        "input_contract": {
            "loader": "customer_intelligence.m5.heldout_data.load_heldout_landmarks_blind",
            "n_rows_loaded": meta["n_rows_loaded"],
            "outcome_columns_accessed": False,
        },
        "sampling": {
            "method": "lowest SHA-256(salt|L|population|msno) scores, then msno order",
            "salt": salt,
            "size_per_population_per_landmark": size,
            "uses_python_hash": False,
        },
        "samples": samples,
        "tolerance_atol": atol,
        "n_checks": len(checks),
        "n_failed": int(sum(not c.get("ok") for c in checks)),
        "max_abs_diff_overall": float(max((c.get("max_abs_diff", 0.0) for c in checks), default=0.0)),
        "checks": checks,
        "runtime_seconds": time.perf_counter() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m5_c_config(repo_root=repo)
    res = run_replay(cfg)
    write_json(Path(args.out), res)
    print(f"m5.c replay ok={res['ok']} checks={res['n_checks']} failed={res['n_failed']} max_abs_diff={res['max_abs_diff_overall']:.3e}", flush=True)
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
