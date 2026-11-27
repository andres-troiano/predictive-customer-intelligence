"""M2 orchestration: cohort, KM survival, reactivation, historical baseline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from customer_intelligence.m2.baseline import fit_historical_mean_baseline
from customer_intelligence.m2.cohort import run_cohort_analysis
from customer_intelligence.m2.config import M2Config
from customer_intelligence.m2.figures import (
    figure_acquisition_volumes,
    figure_active_and_payments,
    figure_empirical_hazard,
    figure_km_curves,
)
from customer_intelligence.m2.reactivation import run_reactivation_analysis
from customer_intelligence.m2.survival import run_survival_analysis


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
        f.write("\n")


def _assert_inputs(cfg: M2Config) -> None:
    missing = []
    if not cfg.m1a_duckdb.exists():
        missing.append(str(cfg.m1a_duckdb))
    if not cfg.m1b_lifecycle_parquet.exists():
        missing.append(str(cfg.m1b_lifecycle_parquet))
    if not cfg.m1b_entitlement_parquet.exists():
        missing.append(str(cfg.m1b_entitlement_parquet))
    # landmarks glob
    landmark_parts = list(Path(cfg.m1c_landmarks_glob.replace("*", "")).parent.glob("landmarks_part_*.parquet"))
    if not landmark_parts:
        # glob pattern may not expand that way
        parent = cfg.repo_root / "data/interim/m1c"
        landmark_parts = list(parent.glob("landmarks_part_*.parquet"))
    if not landmark_parts:
        missing.append(cfg.m1c_landmarks_glob)
    if missing:
        raise FileNotFoundError(
            "Missing M1 analytical inputs required for M2: " + ", ".join(missing)
        )


def run_m2(cfg: M2Config) -> dict[str, Any]:
    _assert_inputs(cfg)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)

    threads = int(cfg.resources.get("duckdb_threads", 4))
    mem = str(cfg.resources.get("duckdb_memory_limit", "12GB"))
    # Avoid naming the DB file "m2.duckdb" while also using a schema named m2
    # (DuckDB treats the file stem as a catalog and the names collide).
    db_path = cfg.interim_dir / "m2_analysis.duckdb"
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    con.execute(f"PRAGMA threads={threads}")
    con.execute(f"PRAGMA memory_limit='{mem}'")
    con.execute("CREATE SCHEMA IF NOT EXISTS analysis")

    print("m2: cohort analysis", flush=True)
    cohort = run_cohort_analysis(con, cfg)
    _write_json(cfg.artifacts_dir / "cohort_analysis.json", cohort)

    print("m2: nonparametric survival", flush=True)
    survival, curves = run_survival_analysis(con, cfg)
    _write_json(cfg.artifacts_dir / "survival_analysis.json", survival)

    print("m2: reactivation and monetization", flush=True)
    reactivation = run_reactivation_analysis(con, cfg)
    _write_json(cfg.artifacts_dir / "reactivation_monetization.json", reactivation)

    print("m2: historical baseline", flush=True)
    baseline = fit_historical_mean_baseline(con, cfg)
    _write_json(cfg.artifacts_dir / "historical_baseline.json", baseline)

    print("m2: figures", flush=True)
    figure_acquisition_volumes(
        cohort["acquisition_volumes"],
        cfg.figures_dir / "acquisition_volumes.png",
    )
    figure_active_and_payments(
        cohort["active_entitlement_by_age"],
        cohort["cumulative_payments_by_age"],
        cfg.figures_dir / "entitlement_and_payments_by_age.png",
    )
    fig_names = figure_km_curves(curves, cfg.figures_dir)
    figure_empirical_hazard(
        survival["acquisition_anchored"]["empirical_hazard"],
        cfg.figures_dir / "empirical_hazard_acquisition.png",
        "Empirical hazard — acquisition-anchored (development)",
    )

    # Guard: held-out must not appear in development roster
    held_out_leak = con.execute(
        f"""
        SELECT COUNT(*) FROM analysis.dev_customers
        WHERE temporal_partition = '{cfg.held_out_partition}'
        """
    ).fetchone()[0]
    if held_out_leak:
        raise RuntimeError("Held-out customers leaked into M2 development roster")

    summary = {
        "milestone": "M2",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "population": cohort["population"],
        "held_out_excluded_from_development": True,
        "held_out_scored": False,
        "artifacts": {
            "cohort_analysis": "artifacts/m2/cohort_analysis.json",
            "survival_analysis": "artifacts/m2/survival_analysis.json",
            "reactivation_monetization": "artifacts/m2/reactivation_monetization.json",
            "historical_baseline": "artifacts/m2/historical_baseline.json",
            "figures": sorted(
                set(
                    [
                        "acquisition_volumes.png",
                        "entitlement_and_payments_by_age.png",
                        "km_acquisition_anchored.png",
                        "km_landmark_conditional.png",
                        "empirical_hazard_acquisition.png",
                        *fig_names,
                    ]
                )
            ),
        },
        "model_selection_hints": survival["timing_evidence_for_model_selection"],
        "baseline_validation_preview": {
            L: {
                "full_mae": baseline["landmarks"][L]["validation_full_monetary"]["errors"][
                    "mae_ntd"
                ],
                "structured_mae": baseline["landmarks"][L][
                    "validation_structured_comparator"
                ]["errors"]["mae_ntd"],
            }
            for L in baseline["landmarks"]
        },
        "constraints_honored": [
            "Reused M1 analytical datasets without lifecycle redesign",
            "Development = initial_train ∪ validation only",
            "Held-out outcomes not inspected for modeling decisions",
            "No Cox / discrete-hazard / direct CLV training",
            "Single-grace ascertainment; inclusive-active risk sets",
            "Zero calendar-duration landmark events retained",
        ],
    }
    _write_json(cfg.artifacts_dir / "m2_run_summary.json", summary)

    # Private console-friendly pointer (no customer ids)
    _write_json(
        cfg.private_artifacts_dir / "run_m2_console.json",
        {
            "n_development": cohort["population"]["n_development_customers"],
            "figures_written": summary["artifacts"]["figures"],
            "baseline_preview": summary["baseline_validation_preview"],
        },
    )

    con.close()
    return summary
