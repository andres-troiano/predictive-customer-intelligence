"""M5.C outcome-blind preflight: freeze verification and inventory reconciliation.

Nothing in this module reads held-out outcome columns. Frozen prediction files
carry only point-in-time fields (keys, predictions, observed payments through T,
population flags), which are checked against the M5.B outcome contract.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m4.renewal import residual_max_day, s1_predict
from customer_intelligence.m5.common_c import FROZEN_MODELS, KEY, pred_path, write_json
from customer_intelligence.m5.config_c import M5CConfig
from customer_intelligence.m5.freeze_b import verify_prediction_freeze
from customer_intelligence.m5.heldout_contract import FORBIDDEN_OUTCOME_COLUMNS
from customer_intelligence.m5.preflight_b import _git_state
from customer_intelligence.m5.protocol import file_sha256


def _issue(issues: list[str], ok: bool, msg: str) -> bool:
    if not ok:
        issues.append(msg)
    return ok


def verify_manifest_digest(cfg: M5CConfig) -> dict[str, Any]:
    man_path = cfg.path("m5_b_manifest")
    observed = file_sha256(man_path)
    expected = str(cfg.raw["owner_expected_manifest_sha256"])
    lock = (cfg.path("m5_b_artifacts") / "FREEZE_COMPLETE.lock").read_text()
    side = json.loads((cfg.path("m5_b_artifacts") / "prediction_freeze_manifest.sha256.json").read_text())
    side_vals = [v for v in side.values() if isinstance(v, str) and len(v) == 64]
    return {
        "manifest_path": str(man_path.relative_to(cfg.repo_root)),
        "observed_sha256": observed,
        "owner_expected_sha256": expected,
        "matches_owner_expected": observed == expected,
        "lock_file_contains_digest": expected in lock,
        "sidecar_contains_digest": expected in side_vals,
    }


def rehash_manifest_files(cfg: M5CConfig) -> dict[str, Any]:
    man = json.loads(cfg.path("m5_b_manifest").read_text())
    mismatches = []
    n_ok = 0
    for rel, meta in man["files"].items():
        p = cfg.repo_root / rel
        if not p.exists():
            mismatches.append({"path": rel, "reason": "missing"})
            continue
        h = file_sha256(p)
        if h != meta["sha256"] or (meta.get("size_bytes") is not None and p.stat().st_size != meta["size_bytes"]):
            mismatches.append({"path": rel, "reason": "hash_or_size", "observed": h, "expected": meta["sha256"]})
        else:
            n_ok += 1
    return {"n_files": len(man["files"]), "n_matched": n_ok, "mismatches": mismatches, "ok": not mismatches}


def file_hash_snapshot(cfg: M5CConfig) -> dict[str, str]:
    man = json.loads(cfg.path("m5_b_manifest").read_text())
    snap = {rel: file_sha256(cfg.repo_root / rel) for rel in man["files"]}
    snap[str(cfg.path("m5_b_manifest").relative_to(cfg.repo_root))] = file_sha256(cfg.path("m5_b_manifest"))
    return snap


def load_frozen(cfg: M5CConfig, landmark: int, model: str) -> pd.DataFrame:
    stem = FROZEN_MODELS[model][0]
    df = pd.read_parquet(pred_path(cfg.path("m5_b_interim"), landmark, stem))
    df["msno"] = df["msno"].astype(str)
    return df


def _keyset(df: pd.DataFrame) -> set[str]:
    return set(df["msno"].astype(str))


def reconcile_populations(cfg: M5CConfig, frozen: dict[int, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    issues: list[str] = []
    cells = {}
    expected = cfg.raw["expected_counts"]
    for L, preds in frozen.items():
        F = _keyset(preds["D2"])
        R = _keyset(preds["D2-R"])
        S = _keyset(preds["B0-S"])
        counts = {"F": len(F), "R": len(R), "S": len(S)}
        exp = {k: int(v) for k, v in expected[str(L)].items()}
        _issue(issues, counts == exp, f"L{L} counts {counts} != expected {exp}")
        _issue(issues, S <= R <= F, f"L{L} nesting S⊆R⊆F failed")
        per_file = {}
        for model, df in preds.items():
            pop = FROZEN_MODELS[model][1]
            target = {"F": F, "R": R, "S": S}[pop]
            dup = int(df.duplicated(KEY).sum())
            ks = _keyset(df)
            lm_ok = bool((df["landmark_days"] == L).all())
            forb = sorted(set(df.columns) & set(FORBIDDEN_OUTCOME_COLUMNS))
            pop_col_ok = bool((df["population"].astype(str) == pop).all())
            in_r_ok = bool((df["in_R"].astype(bool).to_numpy() == df["msno"].isin(R).to_numpy()).all())
            in_s_ok = bool((df["in_S"].astype(bool).to_numpy() == df["msno"].isin(S).to_numpy()).all())
            fin = bool(np.isfinite(df["prediction_scored"].to_numpy(float)).all() and np.isfinite(df["prediction_raw"].to_numpy(float)).all())
            ok = dup == 0 and ks == target and lm_ok and not forb and pop_col_ok and in_r_ok and in_s_ok and fin
            per_file[model] = {
                "n": len(df), "population": pop, "duplicates": dup, "keys_equal_population": ks == target,
                "landmark_ok": lm_ok, "population_column_ok": pop_col_ok, "in_R_flag_ok": in_r_ok,
                "in_S_flag_ok": in_s_ok, "finite": fin, "forbidden_columns": forb, "ok": ok,
            }
            _issue(issues, ok, f"L{L} {model} key/population integrity failed: {per_file[model]}")
        cells[str(L)] = {"counts": counts, "expected": exp, "nesting_ok": S <= R <= F, "files": per_file}
    f30 = _keyset(frozen[30]["D2"])
    f60 = _keyset(frozen[60]["D2"])
    _issue(issues, f30 == f60, "F differs across landmarks")
    return {
        "ok": not issues,
        "issues": issues,
        "cells": cells,
        "identical_F_across_landmarks": {"identical": f30 == f60, "n": len(f30), "symmetric_diff": len(f30 ^ f60)},
        "source": "frozen M5.B prediction files (keys only; population membership is point-in-time)",
    }


def _by_key(df: pd.DataFrame, order: pd.Series, cols: list[str]) -> pd.DataFrame:
    x = df.set_index("msno")[cols].reindex(order.astype(str).to_numpy())
    if x.isna().any().any():
        raise RuntimeError("key alignment produced missing values")
    return x


def reconcile_inventory(cfg: M5CConfig, frozen: dict[int, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    """Deterministic identities across frozen files (no outcomes)."""
    atol = float(cfg.raw["numerical_tolerances"]["prediction_atol"])
    baselines = json.loads(cfg.path("m5_a_baselines").read_text())
    ib = cfg.path("m5_b_interim")
    m5a = cfg.path("m5_a_interim")
    checks: list[dict[str, Any]] = []

    def add(name: str, L: int, ok: bool, **kw: Any) -> None:
        checks.append({"name": name, "landmark": L, "ok": bool(ok), **kw})

    for L, P in frozen.items():
        D = residual_max_day(L)
        K = 5 if L == 30 else 4
        means = baselines["landmarks"][str(L)]["means"]
        # Baseline constants equal historical (development) means exactly.
        for model, key in (("B0", "B0"), ("B0-R", "B0_R"), ("B0-S", "B0_S"), ("B0-150", "B0_150")):
            v = P[model]["prediction_scored"].to_numpy(float)
            add(f"{model}_equals_historical_mean", L, bool(np.all(v == float(means[key]))), value=float(v[0]), historical_mean=float(means[key]))
        # Horizon labelling (H150 auxiliary vs H180).
        for model, df in P.items():
            want = FROZEN_MODELS[model][2]
            add(f"{model}_horizon", L, bool((df["horizon"].astype(str) == want).all()), expected=want)
        # Projection: scored = max(raw, 0).
        for model in ("D1", "D2", "D2-R", "D2-on-R", "D2-150"):
            df = P[model]
            d = float(np.max(np.abs(df["prediction_scored"].to_numpy(float) - np.maximum(df["prediction_raw"].to_numpy(float), 0.0))))
            add(f"{model}_projection_max0", L, d == 0.0, max_abs_diff=d, n_raw_negative=int((df["prediction_raw"] < 0).sum()))
        # D3 product structure.
        d3 = P["D3"]
        q = d3["q_hat"].to_numpy(float)
        add("D3_q_in_unit_interval", L, bool(((q >= 0) & (q <= 1)).all()))
        d_raw = float(np.max(np.abs(d3["prediction_raw"].to_numpy(float) - q * d3["m_raw"].to_numpy(float))))
        d_sc = float(np.max(np.abs(d3["prediction_scored"].to_numpy(float) - q * d3["m_pos"].to_numpy(float))))
        d_mp = float(np.max(np.abs(d3["m_pos"].to_numpy(float) - np.maximum(d3["m_raw"].to_numpy(float), 0.0))))
        add("D3_raw_eq_q_mraw", L, d_raw <= atol, max_abs_diff=d_raw)
        add("D3_scored_eq_q_mpos", L, d_sc <= atol, max_abs_diff=d_sc)
        add("D3_mpos_eq_max_mraw_0", L, d_mp == 0.0, max_abs_diff=d_mp)
        # D2 on R equals D2 (F) restricted to R; *_on_S equal F files restricted to S.
        r_order = P["D2-R"]["msno"]
        d = float(np.max(np.abs(_by_key(P["D2"], r_order, ["prediction_raw"]).to_numpy() - _by_key(P["D2-on-R"], r_order, ["prediction_raw"]).to_numpy())))
        add("D2_on_R_equals_D2_restricted", L, d <= atol, max_abs_diff=d)
        s_order = P["B0-S"]["msno"]
        for sub, full in (("D1-on-S", "D1"), ("D2-on-S", "D2"), ("D3-on-S", "D3")):
            d = float(np.max(np.abs(_by_key(P[full], s_order, ["prediction_scored", "prediction_raw"]).to_numpy() - _by_key(P[sub], s_order, ["prediction_scored", "prediction_raw"]).to_numpy())))
            add(f"{sub}_equals_{full}_restricted", L, d == 0.0, max_abs_diff=d)
        # Survival matrices and alignment with R files.
        keys = pd.read_parquet(ib / "survival" / f"R_keys_L{L}.parquet")
        keys["msno"] = keys["msno"].astype(str)
        same_order = all(bool((P[m]["msno"].to_numpy() == keys["msno"].to_numpy()).all()) for m in ("B0-R", "D2-R", "D2-on-R", "S2a-Full", "S2a-Temporal", "S2a-KM", "S2b-Full", "S2b-Temporal", "S2b-KM"))
        add("R_files_in_survival_key_order", L, same_order, n=len(keys))
        km_b = np.load(ib / "survival" / f"km_curve_L{L}.npy")
        km_a = np.load(m5a / "survival" / f"km_curve_L{L}.npy")
        add("KM_curve_equals_M5A", L, bool(np.array_equal(km_a, km_b)), length=len(km_b))
        S_by: dict[str, np.ndarray] = {}
        for spec in ("full", "temporal"):
            S = np.load(ib / "survival" / f"survival_L{L}_{spec}.npy")
            H = np.load(ib / "survival" / f"hazards_L{L}_{spec}.npy")
            S_by[spec] = S
            shape_ok = S.shape == (len(keys), D + 1) and H.shape == S.shape
            fin = bool(np.isfinite(S).all() and np.isfinite(H).all())
            unit = bool(((S >= 0) & (S <= 1)).all() and ((H >= 0) & (H <= 1)).all())
            mono = bool((np.diff(S, axis=1) <= 1e-12).all())
            recon = float(np.max(np.abs(np.cumprod(1.0 - H, axis=1) - S)))
            summ = pd.read_parquet(ib / "survival" / f"survival_summary_L{L}_{spec}.parquet")
            summ_ok = bool((summ["msno"].astype(str).to_numpy() == keys["msno"].to_numpy()).all()) and float(np.max(np.abs(summ["S_day0"].to_numpy() - S[:, 0]))) == 0.0 and float(np.max(np.abs(summ["S_terminal"].to_numpy() - S[:, -1]))) == 0.0
            add(f"survival_{spec}_integrity", L, shape_ok and fin and unit and mono and recon <= 1e-9 and summ_ok,
                shape=list(S.shape), monotone=mono, unit_interval=unit, hazard_cumprod_max_abs_diff=recon, summary_aligned=summ_ok,
                curve_starts_day0=True)
        # S2a structure.
        m01 = {}
        for label, src in (("Full", "full"), ("Temporal", "temporal"), ("KM", "km")):
            df = P[f"S2a-{label}"]
            sD = df["sD"].to_numpy(float)
            ref = np.full(len(df), float(km_b[D])) if src == "km" else S_by[src][:, D]
            m0 = df["m0"].to_numpy(float)
            m1 = df["m1"].to_numpy(float)
            m01[label] = (m0, m1)
            yhat = sD * m1 + (1 - sD) * m0
            d1 = float(np.max(np.abs(sD - ref)))
            d2 = float(np.max(np.abs(df["prediction_scored"].to_numpy(float) - yhat)))
            d3 = float(np.max(np.abs(df["p_Z1"].to_numpy(float) - sD)) + np.max(np.abs(df["p_Z0"].to_numpy(float) - (1 - sD))))
            d4 = float(np.max(np.abs(df["prediction_raw"].to_numpy(float) - df["prediction_scored"].to_numpy(float))))
            add(f"S2a_{label}_identities", L, max(d1, d2, d3, d4) <= atol and bool((m0 >= 0).all() and (m1 >= 0).all()),
                sD_vs_S_D=d1, yhat_vs_mixture=d2, probs=d3, raw_vs_scored=d4)
        for label in ("Temporal", "KM"):
            d = float(max(np.max(np.abs(m01[label][0] - m01["Full"][0])), np.max(np.abs(m01[label][1] - m01["Full"][1]))))
            add(f"S2a_{label}_same_scenario_components_as_Full", L, d == 0.0, max_abs_diff=d)
        # S2b structure.
        mk = {}
        for label, src in (("Full", "full"), ("Temporal", "temporal"), ("KM", "km")):
            df = P[f"S2b-{label}"]
            m = df[[f"m_k{k}" for k in range(1, K + 1)]].to_numpy(float)
            pi = df[[f"pi_k{k}" for k in range(1, K + 1)]].to_numpy(float)
            mk[label] = m
            S = np.tile(km_b, (len(df), 1)) if src == "km" else S_by[src]
            cuts = [30, 60, 90, 120] if L == 30 else [30, 60, 90]
            sc = [S[:, c] for c in cuts]
            ref = np.column_stack([1 - sc[0]] + [sc[i] - sc[i + 1] for i in range(len(sc) - 1)] + [sc[-1]])
            d1 = float(np.max(np.abs(pi - ref)))
            d2 = float(np.max(np.abs(df["prediction_scored"].to_numpy(float) - (pi * m).sum(axis=1))))
            d3 = float(np.max(np.abs(pi.sum(axis=1) - 1.0)))
            add(f"S2b_{label}_identities", L, max(d1, d2) <= atol and d3 <= 1e-8 and bool((pi >= -1e-12).all()),
                pi_vs_survival_differences=d1, yhat_vs_mixture=d2, pi_sum_minus_one=d3)
        for label in ("Temporal", "KM"):
            d = float(np.max(np.abs(mk[label] - mk["Full"])))
            add(f"S2b_{label}_same_scenario_components_as_Full", L, d == 0.0, max_abs_diff=d)
        # Hybrids: Full primary, exact routing identity over all of F.
        f_order = P["D2"]["msno"]
        d2s = _by_key(P["D2"], f_order, ["prediction_scored"])["prediction_scored"].to_numpy()
        for hyb, s2 in (("Hybrid-S2a", "S2a-Full"), ("Hybrid-S2b", "S2b-Full")):
            h = P[hyb].set_index("msno").reindex(f_order.to_numpy())
            in_r = f_order.isin(set(r_order)).to_numpy()
            s2v = P[s2].set_index("msno")["prediction_scored"].reindex(f_order.to_numpy()).to_numpy()
            rec = np.where(in_r, s2v, d2s)
            d = float(np.max(np.abs(h["prediction_scored"].to_numpy(float) - rec)))
            route_ok = bool((h["route_S2"].astype(bool).to_numpy() == in_r).all() and (h["route_D2"].astype(bool).to_numpy() == ~in_r).all())
            add(f"{hyb}_full_reconstruction", L, d == 0.0 and route_ok, max_abs_diff=d, route_ok=route_ok, n_route_S2=int(in_r.sum()))
        for src in ("Temporal", "KM"):
            ok = all(len(P[f"S2{v}-{src}"]) == len(r_order) for v in ("a", "b"))
            add(f"Hybrid_{src}_reconstructible_not_evaluated", L, ok,
                note="Temporal/KM hybrid variants are reconstructible from frozen S2 sensitivity files but were not prespecified; not evaluated")
        # S1: p * sum S(d_k) from frozen schedule and frozen survival curves.
        sched = pd.read_parquet(ib / f"s1_schedule_L{L}.parquet")
        sched["msno"] = sched["msno"].astype(str)
        s_keys_ok = set(sched["msno"]) == set(s_order)
        pos = pd.Series(np.arange(len(keys)), index=keys["msno"])
        sp = pos.loc[sched["msno"]].to_numpy()
        r_vs_feat = bool((sched["expire_at_landmark"].astype(bool).to_numpy() == (sched["r"].to_numpy() == 0)).all())
        for label, src in (("Full", "full"), ("Temporal", "temporal"), ("KM", "km")):
            pred = s1_predict(sched, None, km_curve=km_b, model_id="x") if src == "km" else s1_predict(sched, S_by[src][sp], model_id="x")
            fz = P[f"S1-{label}"].set_index("msno").reindex(sched["msno"].to_numpy())
            d = float(np.max(np.abs(fz["prediction_scored"].to_numpy(float) - pred["prediction_scored"].to_numpy(float))))
            dn = float(np.max(np.abs(fz["N_hat"].to_numpy(float) - pred["N_hat"].to_numpy(float))))
            add(f"S1_{label}_reconstruction", L, max(d, dn) <= atol and s_keys_ok and r_vs_feat, max_abs_diff=d, n_hat_max_abs_diff=dn)
        # observed_payments_ntd (point-in-time P(L)) consistent across all files.
        ref_obs = P["D2"].set_index("msno")["observed_payments_ntd"]
        worst = 0.0
        for model, df in P.items():
            o = df.set_index("msno")["observed_payments_ntd"]
            worst = max(worst, float(np.max(np.abs(o.to_numpy(float) - ref_obs.reindex(o.index).to_numpy(float)))))
        add("observed_payments_consistent_across_files", L, worst == 0.0, max_abs_diff=worst)

    return {"ok": all(c["ok"] for c in checks), "n_checks": len(checks), "checks": checks}


def run_replay_subprocess(cfg: M5CConfig) -> dict[str, Any]:
    out = cfg.artifacts_dir / "outcome_blind_replay.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(cfg.repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("MPLCONFIGDIR", str(cfg.repo_root / ".cache" / "mpl"))
    env.setdefault("LOKY_MAX_CPU_COUNT", "4")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "customer_intelligence.m5.replay_c", "--out", str(out)],
        cwd=str(cfg.repo_root), env=env, capture_output=True, text=True,
    )
    res = json.loads(out.read_text()) if out.exists() else {"ok": False}
    return {
        "ok": bool(proc.returncode == 0 and res.get("ok")),
        "returncode": proc.returncode,
        "fresh_process_pid": res.get("process", {}).get("pid"),
        "parent_pid": os.getpid(),
        "n_checks": res.get("n_checks"),
        "n_failed": res.get("n_failed"),
        "max_abs_diff_overall": res.get("max_abs_diff_overall"),
        "tolerance_atol": res.get("tolerance_atol"),
        "sample_size_per_population_per_landmark": res.get("sampling", {}).get("size_per_population_per_landmark"),
        "artifact": str(out.relative_to(cfg.repo_root)),
        "artifact_sha256": file_sha256(out) if out.exists() else None,
        "stdout_tail": proc.stdout[-500:],
        "stderr_tail": proc.stderr[-500:] if proc.returncode else "",
        "runtime_seconds": time.perf_counter() - t0,
    }


def run_preflight(cfg: M5CConfig) -> dict[str, Any]:
    """Outcome-blind preflight. Returns summary with ``ok`` and blocking ``issues``."""
    t0 = time.perf_counter()
    issues: list[str] = []
    digest = verify_manifest_digest(cfg)
    _issue(issues, digest["matches_owner_expected"] and digest["lock_file_contains_digest"] and digest["sidecar_contains_digest"],
           f"M5.B manifest digest mismatch: {digest}")
    freeze = verify_prediction_freeze(cfg.repo_root)
    _issue(issues, bool(freeze.get("ok")), f"verify_prediction_freeze failed: {freeze.get('issues')}")
    rehash = rehash_manifest_files(cfg)
    _issue(issues, rehash["ok"], f"manifest file rehash mismatches: {rehash['mismatches']}")

    frozen = {L: {m: load_frozen(cfg, L, m) for m in FROZEN_MODELS} for L in cfg.landmarks_days}
    pops = reconcile_populations(cfg, frozen)
    issues.extend(pops["issues"])
    inv = reconcile_inventory(cfg, frozen)
    for c in inv["checks"]:
        _issue(issues, c["ok"], f"inventory check failed: {c['name']} L{c['landmark']}")
    replay = run_replay_subprocess(cfg)
    _issue(issues, replay["ok"], f"independent replay failed: {replay}")

    return {
        "ok": not issues,
        "issues": issues,
        "outcome_columns_accessed": False,
        "manifest_digest": digest,
        "verify_prediction_freeze": {k: freeze.get(k) for k in ("ok", "issues", "manifest_sha256", "freeze_status")},
        "manifest_file_rehash": rehash,
        "populations": pops,
        "inventory": inv,
        "independent_replay": replay,
        "git": _git_state(cfg.repo_root),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": time.perf_counter() - t0,
    }


def write_preflight_record(cfg: M5CConfig, preflight: dict[str, Any], spec_sha256: str) -> dict[str, Any]:
    rec = {
        "preflight_complete": bool(preflight["ok"]),
        "evaluation_specification": cfg.raw["paths"]["eval_spec"],
        "evaluation_specification_sha256": spec_sha256,
        "m5_b_manifest_sha256": preflight["manifest_digest"]["observed_sha256"],
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "outcome_columns_accessed_before_record": False,
    }
    pre_sha = write_json(cfg.artifacts_dir / "preflight.json", {**preflight, "record": rec})
    rec["preflight_json_sha256"] = pre_sha
    write_json(cfg.artifacts_dir / "PREFLIGHT_COMPLETE.json", rec)
    return rec
