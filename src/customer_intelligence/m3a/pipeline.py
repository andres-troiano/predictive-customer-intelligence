"""M3.A orchestration: datasets, train-only KM, validation evaluation."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m3a.config import M3AConfig
from customer_intelligence.m3a.datasets import (
    build_customer_outcome_table,
    load_eligible_landmarks,
    outcome_diagnostics,
    write_prediction_grid_parquet,
    write_training_rows_parquet,
)
from customer_intelligence.m3a.evaluate import evaluate_km_on_validation, plot_km_validation
from customer_intelligence.m3a.features import predictor_catalog
from customer_intelligence.m3a.km_daily import (
    daily_event_fractions_from_training_rows,
    fit_daily_km,
    reconcile_km_with_training_rows,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
        f.write("\n")


def _assert_inputs(cfg: M3AConfig) -> None:
    missing = []
    if not cfg.m1b_lifecycle_parquet.exists():
        missing.append(str(cfg.m1b_lifecycle_parquet))
    parent = cfg.repo_root / "data/interim/m1c"
    if not list(parent.glob("landmarks_part_*.parquet")):
        missing.append(cfg.m1c_landmarks_glob)
    if missing:
        raise FileNotFoundError("Missing M1 inputs for M3.A: " + ", ".join(missing))


def _reconcile_counts(diag: dict[str, Any], cfg: M3AConfig) -> dict[str, Any]:
    expected = cfg.reconciliation_checks
    report: dict[str, Any] = {"note": expected.get("note"), "landmarks": {}}
    ok = True
    for L_str, exp in expected.items():
        if L_str == "note":
            continue
        got = diag["by_landmark"][L_str]
        train = got["by_partition"]["initial_train"]
        val = got["by_partition"]["validation"]
        row = {
            "expected": exp,
            "observed": {
                "train_eligible": train["n_eligible"],
                "validation_eligible": val["n_eligible"],
                "combined_events_h150": got["n_events_combined"],
                "combined_day0_events": got["n_day0_events_combined"],
            },
        }
        diffs = {
            k: row["observed"][k] - exp[k]
            for k in exp
        }
        row["diffs"] = diffs
        row["match"] = all(v == 0 for v in diffs.values())
        if not row["match"]:
            ok = False
        report["landmarks"][L_str] = row
    report["all_match"] = ok
    return report


def run_m3a(cfg: M3AConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    _assert_inputs(cfg)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)

    batch = int(cfg.resources.get("parquet_batch_customers", 20000))

    print("m3a: load eligible landmarks + as-of-C outcomes", flush=True)
    landmarks = load_eligible_landmarks(cfg)
    customers = build_customer_outcome_table(cfg, landmarks)

    # Persist compact customer-level table (local)
    cust_path = cfg.interim_dir / "survival_customers.parquet"
    customers.to_parquet(cust_path, index=False)

    diag = outcome_diagnostics(customers)
    recon = _reconcile_counts(diag, cfg)
    if not recon["all_match"]:
        print(
            "WARNING: reconciliation counts differ from M1/M2 checks: "
            f"{json.dumps(recon, default=str)}",
            flush=True,
        )

    allowlist = predictor_catalog(cfg.predictor_allowlist)
    missingness = {}
    for L, sub in customers.groupby("landmark_days"):
        miss = {}
        for col in cfg.predictor_allowlist:
            miss[col] = float(sub[col].isna().mean())
        missingness[str(L)] = miss

    print("m3a: materialize training rows and prediction grids", flush=True)
    row_counts: dict[str, Any] = {"training": {}, "prediction": {}}
    for L in cfg.landmarks:
        tr = write_training_rows_parquet(
            customers,
            cfg.interim_dir / f"train_person_day_L{L}.parquet",
            partition="initial_train",
            landmark_days=L,
            batch_customers=batch,
        )
        row_counts["training"][str(L)] = tr
        pr = write_prediction_grid_parquet(
            customers,
            cfg.interim_dir / f"val_prediction_grid_L{L}.parquet",
            partition="validation",
            landmark_days=L,
            predictor_cols=cfg.predictor_allowlist,
            batch_customers=max(1000, batch // 4),
        )
        row_counts["prediction"][str(L)] = pr

    print("m3a: fit train-only daily KM + evaluate validation", flush=True)
    km_artifacts: dict[str, Any] = {}
    eval_artifacts: dict[str, Any] = {}
    for L, residual_max in cfg.landmarks.items():
        train = customers.loc[
            (customers["temporal_partition"] == "initial_train")
            & (customers["landmark_days"] == L)
            & customers["outcome_usable"]
        ]
        val = customers.loc[
            (customers["temporal_partition"] == "validation")
            & (customers["landmark_days"] == L)
        ]
        km = fit_daily_km(
            train["residual_duration_days"].to_numpy(dtype=int),
            train["event_indicator"].to_numpy(dtype=int),
            residual_max_day=residual_max,
            landmark_days=L,
            fit_partition="initial_train",
            observation_cutoff=cfg.observation_cutoff("initial_train").isoformat(),
        )

        # Independent training-row hazard reconciliation (stream sample via numpy)
        # Reconstruct day counts from customer durations (equivalent to expanded rows).
        durs = train["residual_duration_days"].to_numpy(dtype=int)
        evs = train["event_indicator"].to_numpy(dtype=int)
        # Expand only day index counts without full feature materialization
        days_list = []
        y_list = []
        for dur, ev in zip(durs, evs):
            if ev == 1:
                days_list.extend(range(0, int(dur)))
                y_list.extend([0] * int(dur))
                days_list.append(int(dur))
                y_list.append(1)
            else:
                days_list.extend(range(0, int(dur) + 1))
                y_list.extend([0] * (int(dur) + 1))
        fracs = daily_event_fractions_from_training_rows(
            np.asarray(days_list, dtype=int),
            np.asarray(y_list, dtype=int),
            residual_max,
        )
        row_recon = reconcile_km_with_training_rows(km, fracs)

        km_path = cfg.artifacts_dir / f"km_daily_L{L}.json"
        payload = km.to_dict()
        payload["training_row_hazard_reconciliation"] = row_recon
        _write_json(km_path, payload)
        # Also write CSV curve for easy inspection
        km.to_frame().to_csv(cfg.artifacts_dir / f"km_daily_L{L}.csv", index=False)

        ev = evaluate_km_on_validation(
            km, val, eval_days=cfg.evaluation_residual_days[L]
        )
        eval_artifacts[str(L)] = ev
        plot_km_validation(
            km, val, cfg.figures_dir / f"km_train_vs_validation_L{L}.png"
        )
        km_artifacts[str(L)] = {
            "n_train": km.n_customers,
            "n_events": km.n_events_total,
            "terminal_survival": km.survival_at(residual_max),
            "reconciliation": km.reconciliation,
            "training_row_hazard_reconciliation": row_recon,
            "survival_at_eval_days": {
                str(d): km.survival_at(d) for d in cfg.evaluation_residual_days[L]
            },
        }

    # Partition isolation guard
    if (customers["temporal_partition"] == cfg.held_out_partition).any():
        raise RuntimeError("Held-out customers present in M3.A customer table")

    elapsed = time.perf_counter() - t0
    summary = {
        "milestone": "M3.A",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "observation_cutoffs": {
            k: v.isoformat() for k, v in cfg.partition_cutoffs.items()
        },
        "population": {
            "development_partitions": list(cfg.development_partitions),
            "held_out_excluded": True,
            "n_eligible_rows": int(len(customers)),
        },
        "predictor_allowlist": cfg.predictor_allowlist,
        "predictor_catalog": allowlist,
        "predictor_missingness_by_landmark": missingness,
        "outcome_diagnostics": diag,
        "reconciliation_vs_m1_m2": recon,
        "row_counts": row_counts,
        "km_baseline": km_artifacts,
        "validation_evaluation": eval_artifacts,
        "artifacts": {
            "customer_table": str(cust_path.relative_to(cfg.repo_root)),
            "km_curves": [f"km_daily_L{L}.json" for L in cfg.landmarks],
            "figures": [f"km_train_vs_validation_L{L}.png" for L in cfg.landmarks],
        },
        "resource_use": {
            "elapsed_seconds": round(elapsed, 2),
            "customer_table_rows": int(len(customers)),
        },
        "deferred_to_m3b": [
            "logistic regression",
            "Cox models",
            "hyperparameter tuning",
            "learned feature transforms / model selection",
        ],
        "constraints_honored": [
            "Train-only KM fit at historical cutoff 2015-11-01",
            "Validation scored with frozen predictions at cutoff 2016-07-01",
            "Held-out and outside-primary outcomes not used",
            "Day-0 events retained; residual grids 0..120 / 0..90",
            "No IPCW; complete-follow-up Brier used when status known",
        ],
    }
    _write_json(cfg.artifacts_dir / "m3a_run_summary.json", summary)
    _write_json(cfg.artifacts_dir / "outcome_diagnostics.json", diag)
    _write_json(cfg.artifacts_dir / "predictor_allowlist.json", {
        "allowlist": cfg.predictor_allowlist,
        "catalog": allowlist,
        "missingness_by_landmark": missingness,
        "notes": cfg.raw["analysis"]["predictor_notes"],
    })
    _write_json(cfg.artifacts_dir / "validation_evaluation.json", eval_artifacts)
    _write_json(cfg.artifacts_dir / "row_counts.json", row_counts)
    _write_json(cfg.artifacts_dir / "reconciliation_checks.json", recon)
    _write_json(
        cfg.private_artifacts_dir / "run_m3a_console.json",
        {
            "elapsed_seconds": summary["resource_use"]["elapsed_seconds"],
            "reconciliation_all_match": recon["all_match"],
            "km_terminal": {
                L: km_artifacts[L]["terminal_survival"] for L in km_artifacts
            },
        },
    )
    return summary
