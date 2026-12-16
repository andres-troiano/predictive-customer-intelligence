"""M5.C held-out monetary evaluation on frozen predictions."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.metrics import monetary_metrics, projection_diagnostics
from customer_intelligence.m4.renewal import residual_max_day
from customer_intelligence.m4.scenarios import assign_binary_Z, assign_interval_k
from customer_intelligence.m5.bootstrap_c import cross_landmark_bootstrap, cross_landmark_delta_method_se, paired_rmse_bootstrap
from customer_intelligence.m5.common_c import (
    FROZEN_MODELS,
    KEY,
    RESTRICTED_FROM,
    SKILL_BASELINE,
    TABLE_MODELS,
    one_to_one_merge,
)
from customer_intelligence.m5.config_c import M5CConfig

POP_BASE = {"F": "D2", "R": "D2-R", "S": "B0-S"}
RAW_DIFFERS = {"D1", "D2", "D2-R", "D2-on-R", "D2-150", "D3", "D1-on-S", "D2-on-S", "D3-on-S", "D1-on-R", "D3-on-R"}


def _aligned(df: pd.DataFrame, order: pd.Series, cols: list[str], *, landmark: int) -> pd.DataFrame:
    x = df.set_index("msno").reindex(order.astype(str).to_numpy())
    if x["landmark_days"].isna().any() or not (x["landmark_days"] == landmark).all():
        raise RuntimeError("prediction keys do not cover population")
    out = x[cols].reset_index(drop=True)
    if out.isna().any().any():
        raise RuntimeError(f"missing aligned values in {cols}")
    return out


def build_frames(
    cfg: M5CConfig,
    frozen: dict[int, dict[str, pd.DataFrame]],
    outcomes: pd.DataFrame,
    pay: pd.DataFrame,
    lab: pd.DataFrame,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Wide evaluation frames per landmark and population, joined only by keys."""
    frames: dict[int, dict[str, pd.DataFrame]] = {}
    for L, P in frozen.items():
        D = residual_max_day(L)
        out_L = outcomes.loc[(outcomes["landmark_days"] == L) & outcomes["monetary_label_mature"].astype(bool)].copy()
        out_L = out_L.rename(columns={"observed_payments_ntd": "observed_payments_m1c"})
        res: dict[str, pd.DataFrame] = {}
        for pop in ("F", "R", "S"):
            base = P[POP_BASE[pop]][["msno", "landmark_days", "observed_payments_ntd", "in_R", "in_S"]].copy().reset_index(drop=True)
            order = base["msno"]
            cols: dict[str, Any] = {}
            for model, (_, mpop, _) in FROZEN_MODELS.items():
                if mpop != pop:
                    continue
                a = _aligned(P[model], order, ["prediction_scored", "prediction_raw"], landmark=L)
                cols[f"pred::{model}"] = a["prediction_scored"].to_numpy(float)
                cols[f"raw::{model}"] = a["prediction_raw"].to_numpy(float)
            for model, (src, rpop) in RESTRICTED_FROM.items():
                if rpop != pop:
                    continue
                a = _aligned(P[src], order, ["prediction_scored", "prediction_raw"], landmark=L)
                cols[f"pred::{model}"] = a["prediction_scored"].to_numpy(float)
                cols[f"raw::{model}"] = a["prediction_raw"].to_numpy(float)
            d3 = _aligned(P["D3"], order, ["q_hat", "m_raw", "m_pos"], landmark=L)
            for c in d3.columns:
                cols[f"d3::{c}"] = d3[c].to_numpy(float)
            if pop in ("R", "S"):
                K = 5 if L == 30 else 4
                a = _aligned(P["S2a-Full"], order, ["m0", "m1"], landmark=L)
                cols["s2a::m0"] = a["m0"].to_numpy(float)
                cols["s2a::m1"] = a["m1"].to_numpy(float)
                b = _aligned(P["S2b-Full"], order, [f"m_k{k}" for k in range(1, K + 1)], landmark=L)
                for k in range(1, K + 1):
                    cols[f"s2b::m_k{k}"] = b[f"m_k{k}"].to_numpy(float)
                for src in ("Full", "Temporal", "KM"):
                    cols[f"s2a::sD::{src}"] = _aligned(P[f"S2a-{src}"], order, ["sD"], landmark=L)["sD"].to_numpy(float)
                    pi = _aligned(P[f"S2b-{src}"], order, [f"pi_k{k}" for k in range(1, K + 1)], landmark=L)
                    for k in range(1, K + 1):
                        cols[f"s2b::pi_k{k}::{src}"] = pi[f"pi_k{k}"].to_numpy(float)
            if pop == "S":
                s1 = _aligned(P["S1-Full"], order, ["p", "n_opportunities", "r", "expire_at_landmark"], landmark=L)
                for c in s1.columns:
                    cols[f"s1::{c}"] = s1[c].to_numpy(float)
                for src in ("Full", "Temporal", "KM"):
                    cols[f"s1::N_hat::{src}"] = _aligned(P[f"S1-{src}"], order, ["N_hat"], landmark=L)["N_hat"].to_numpy(float)
            frame = pd.concat([base, pd.DataFrame(cols)], axis=1)
            sub = out_L.loc[out_L["msno"].isin(set(order))]
            frame = one_to_one_merge(frame, sub, on=KEY, context=f"L{L} {pop} outcomes")
            pj = pay.loc[pay["msno"].isin(set(order))]
            frame = one_to_one_merge(frame, pj.assign(landmark_days=L), on=KEY, context=f"L{L} {pop} payment windows")
            if pop in ("R", "S"):
                lj = lab.loc[lab["landmark_days"] == L]
                lj = lj.loc[lj["msno"].isin(set(order))]
                frame = one_to_one_merge(frame, lj, on=KEY, context=f"L{L} {pop} survival labels")
                usable = frame["outcome_usable"].astype(bool)
                if not usable.all():
                    raise RuntimeError(f"L{L} {pop}: {int((~usable).sum())} unusable survival labels")
                frame["scenario_Z"] = [assign_binary_Z(e, u, D) for e, u in zip(frame["event_indicator"], frame["residual_duration_days"])]
                frame["scenario_k"] = [assign_interval_k(e, u, L) for e, u in zip(frame["event_indicator"], frame["residual_duration_days"])]
            if not np.array_equal(frame["observed_payments_ntd"].to_numpy(float), frame["observed_payments_m1c"].to_numpy(float)):
                raise RuntimeError(f"L{L} {pop}: frozen observed payments disagree with M1.C")
            frame["y"] = frame["remaining_payments_ntd"].astype(float)
            frame["y150"] = frame[f"rem150_l{L}"].astype(float)
            frame["n150"] = frame[f"n150_l{L}"].astype(float)
            frame["y_total"] = frame["observed_payments_ntd"].astype(float) + frame["y"]
            frame["acq_month"] = pd.to_datetime(frame["acquisition_date"]).dt.strftime("%Y-%m")
            if frame["y"].isna().any():
                raise RuntimeError(f"L{L} {pop}: missing remaining labels")
            res[pop] = frame
        frames[L] = res
    return frames


def _metrics_row(frame: pd.DataFrame, model: str, target: str, baseline_mse: float | None) -> dict[str, Any]:
    y = frame[target].to_numpy(float)
    p = frame[f"pred::{model}"].to_numpy(float)
    obs = frame["observed_payments_ntd"].to_numpy(float)
    yt = obs + y
    m = monetary_metrics(y, p, y_total=yt, observed=obs, acquisition_month=frame["acq_month"].to_numpy(), baseline_mse=baseline_mse)
    e = p - y
    m.update(
        {
            "model": model,
            "zero_actual_prevalence": float(np.mean(y == 0)),
            "sum_predicted": float(np.sum(p)),
            "sum_actual": float(np.sum(y)),
            "aggregate_signed_error": float(np.sum(e)),
            "sum_predicted_total_value": float(np.sum(obs + p)),
            "sum_actual_total_value": float(np.sum(yt)),
        }
    )
    if model in RAW_DIFFERS:
        m["projection"] = projection_diagnostics(y, frame[f"raw::{model}"].to_numpy(float))
    return m


def monetary_tables(frames: dict[int, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for L, fr in frames.items():
        cell: dict[str, Any] = {}
        for table, models in TABLE_MODELS.items():
            pop, horizon = table.split("_")
            frame = fr[pop]
            target = "y150" if horizon == "H150" else "y"
            base = SKILL_BASELINE[table]
            base_mse = float(np.mean((frame[f"pred::{base}"].to_numpy(float) - frame[target].to_numpy(float)) ** 2))
            rows = [_metrics_row(frame, m, target, base_mse) for m in models]
            cell[table] = {"population": pop, "horizon": horizon, "n": int(len(frame)), "skill_baseline": base, "baseline_mse": base_mse, "rows": rows}
        out[str(L)] = cell
    return out


def run_pairwise(
    frames: dict[int, dict[str, pd.DataFrame]],
    comps: list[dict[str, Any]],
    *,
    cfg: M5CConfig,
    bonferroni: bool,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    b = cfg.raw["bootstrap"]
    results, boots_all = [], {}
    for c in comps:
        t0 = time.perf_counter()
        frame = frames[int(c["landmark"])][c["population"]]
        target = "y150" if c["horizon"] == "H150" else "y"
        y = frame[target].to_numpy(float)
        s, boots = paired_rmse_bootstrap(
            y,
            frame[f"pred::{c['model_a']}"].to_numpy(float),
            frame[f"pred::{c['model_b']}"].to_numpy(float),
            n_boot=int(b["n_replicates"]),
            seed=int(c["seed"]),
            batch_size=int(b["batch_size"]),
            nominal_q=tuple(b["nominal_ci"]),
            bonferroni_q=tuple(b["bonferroni_ci"]) if bonferroni else None,
            mc_mult=float(b["tail_sensitivity"]["mc_se_multiplier"]),
        )
        favored = c["model_a"] if s["point"] < 0 else (c["model_b"] if s["point"] > 0 else "tie")
        results.append({**{k: v for k, v in c.items()}, **s, "favored_by_point": favored, "runtime_seconds": time.perf_counter() - t0})
        boots_all[c.get("id", c["label"])] = boots
        print(f"  bootstrap {c['label']}: point={s['point']:.4f} CI=[{s['nominal_ci_low']:.4f},{s['nominal_ci_high']:.4f}]", flush=True)
    return results, boots_all


def run_cross_landmark(frames: dict[int, dict[str, pd.DataFrame]], comp: dict[str, Any], *, cfg: M5CConfig) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    b = cfg.raw["bootstrap"]
    f30 = frames[30]["F"].reset_index(drop=True)
    f60 = frames[60]["F"]
    if f30["msno"].duplicated().any() or f60["msno"].duplicated().any():
        raise RuntimeError("duplicate F customers")
    if set(f30["msno"]) != set(f60["msno"]):
        raise RuntimeError("F customers differ across landmarks")
    f60 = f60.set_index("msno").loc[f30["msno"].to_numpy()].reset_index()
    if not np.array_equal(f30["msno"].to_numpy(), f60["msno"].to_numpy()):
        raise RuntimeError("cross-landmark key alignment failed")
    s, boots = cross_landmark_bootstrap(
        f30["y"].to_numpy(float), f30["pred::D2"].to_numpy(float), f30["pred::B0"].to_numpy(float),
        f60["y"].to_numpy(float), f60["pred::D2"].to_numpy(float), f60["pred::B0"].to_numpy(float),
        n_boot=int(b["n_replicates"]), seed=int(comp["seed"]), batch_size=int(b["batch_size"]),
        nominal_q=tuple(b["nominal_ci"]), bonferroni_q=tuple(b["bonferroni_ci"]),
        mc_mult=float(b["tail_sensitivity"]["mc_se_multiplier"]),
    )
    dm = cross_landmark_delta_method_se(f30["y"], f30["pred::D2"], f60["y"], f60["pred::D2"])
    d = s["statistics"]["delta_rmse_L60_minus_L30"]
    s["delta_method_se_delta_rmse"] = dm
    s["se_ratio_boot_over_delta_method"] = d["bootstrap_se"] / dm if dm else None
    s["favored_by_point"] = "D2@L60" if d["point"] < 0 else "D2@L30"
    return {**comp, **s}, boots
