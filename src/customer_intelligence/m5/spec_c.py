"""Machine-readable M5.C evaluation specification (written before outcome access)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from customer_intelligence.m5.bootstrap_c import resolve_seed
from customer_intelligence.m5.config_c import M5CConfig
from customer_intelligence.m5.protocol import file_sha256

DELTA_DEF = "Delta_RMSE = RMSE_A - RMSE_B on projected (scored) predictions; negative favors A"

PRIMARY: list[dict[str, Any]] = [
    {"id": "P1", "label": "L30: D2 vs B0 on F", "landmark": 30, "population": "F", "model_a": "D2", "model_b": "B0", "horizon": "H180"},
    {"id": "P2", "label": "L30: D3 vs D2 on F", "landmark": 30, "population": "F", "model_a": "D3", "model_b": "D2", "horizon": "H180"},
    {"id": "P3", "label": "L30: S2a-Full vs D2-R on R", "landmark": 30, "population": "R", "model_a": "S2a-Full", "model_b": "D2-R", "horizon": "H180"},
    {"id": "P4", "label": "L30: S2b-Full vs S2a-Full on R", "landmark": 30, "population": "R", "model_a": "S2b-Full", "model_b": "S2a-Full", "horizon": "H180"},
    {"id": "P5", "label": "L60: D2 vs B0 on F", "landmark": 60, "population": "F", "model_a": "D2", "model_b": "B0", "horizon": "H180"},
    {"id": "P6", "label": "L60: D3 vs D2 on F", "landmark": 60, "population": "F", "model_a": "D3", "model_b": "D2", "horizon": "H180"},
    {"id": "P7", "label": "L60: S2a-Full vs D2-R on R", "landmark": 60, "population": "R", "model_a": "S2a-Full", "model_b": "D2-R", "horizon": "H180"},
    {"id": "P8", "label": "L60: S2b-Full vs S2a-Full on R", "landmark": 60, "population": "R", "model_a": "S2b-Full", "model_b": "S2a-Full", "horizon": "H180"},
    {"id": "P9", "label": "D2 L60 vs D2 L30 on identical F", "landmark": None, "population": "F (identical customers at L30 and L60)", "model_a": "D2@L60", "model_b": "D2@L30", "horizon": "H180"},
]


def _pairwise(L: int, a: str, b: str, pop: str, horizon: str, suffix: str = "") -> dict[str, Any]:
    pop_lbl = f"{pop} H150" if horizon == "H150" else pop
    return {"label": f"L{L}: {a} vs {b} on {pop_lbl}{suffix}", "landmark": L, "population": pop, "model_a": a, "model_b": b, "horizon": horizon}


def secondary_comparisons() -> list[dict[str, Any]]:
    out = []
    for L in (30, 60):
        out += [
            _pairwise(L, "D1", "B0", "F", "H180"),
            _pairwise(L, "D2", "D1", "F", "H180"),
            _pairwise(L, "Hybrid-S2a", "D2", "F", "H180"),
            _pairwise(L, "Hybrid-S2b", "D2", "F", "H180"),
            _pairwise(L, "D2-R", "D2-on-R", "R", "H180"),
            _pairwise(L, "S2b-Full", "D2-R", "R", "H180"),
            _pairwise(L, "S1-Full", "D2-150", "S", "H150"),
            _pairwise(L, "S1-Full", "S1-KM", "S", "H150"),
            _pairwise(L, "S1-Full", "S1-Temporal", "S", "H150"),
        ]
    for c in out:
        c["family"] = "secondary"
        c["m4e_label"] = c["label"].replace("D2-on-R", "D2")
    return out


def supplementary_h150_comparisons() -> list[dict[str, Any]]:
    out = []
    for L in (30, 60):
        out += [_pairwise(L, "S1-Temporal", "B0-150", "S", "H150"), _pairwise(L, "S1-Full", "B0-150", "S", "H150")]
    for c in out:
        c["family"] = "supplementary_h150"
        c["m4e_label"] = c["label"]
    return out


def exploratory_comparisons() -> list[dict[str, Any]]:
    out = []
    for L in (30, 60):
        out += [
            _pairwise(L, "S2a-Temporal", "S2a-Full", "R", "H180", " (exploratory)"),
            _pairwise(L, "S2b-Temporal", "S2b-Full", "R", "H180", " (exploratory)"),
            _pairwise(L, "S2a-Temporal", "D2-R", "R", "H180", " (exploratory)"),
            _pairwise(L, "S2b-Temporal", "D2-R", "R", "H180", " (exploratory)"),
            _pairwise(L, "S2a-KM", "S2a-Full", "R", "H180", " (exploratory)"),
            _pairwise(L, "S2b-KM", "S2b-Full", "R", "H180", " (exploratory)"),
        ]
    for c in out:
        c["family"] = "exploratory"
        c["m4e_label"] = c["label"] if "KM" not in c["label"] else None
    return out


def survival_comparisons() -> list[dict[str, Any]]:
    out = []
    for L in (30, 60):
        for a, b in (("temporal", "km"), ("full", "km"), ("full", "temporal")):
            out.append({"label": f"L{L}: survival MDB {a} over {b} on R", "landmark": L, "population": "R", "model_a": a, "model_b": b, "family": "survival"})
    return out


def build_evaluation_specification(cfg: M5CConfig, preflight: dict[str, Any]) -> dict[str, Any]:
    bcfg = cfg.raw["bootstrap"]
    seeds_path = cfg.path("m4_bootstrap_seeds")
    primary = []
    for p in PRIMARY:
        s = resolve_seed(p["label"], family="primary", cfg_bootstrap=bcfg, manifest_path=seeds_path)
        primary.append(
            {
                **p,
                "family": "primary",
                "estimand": (
                    "RMSE(D2, L60) - RMSE(D2, L30) on identical F customers (joint pairing); "
                    "reported with 1 - MSE_L60/MSE_L30 and skill change"
                    if p["id"] == "P9"
                    else DELTA_DEF
                ),
                "orientation": "A minus B; negative favors A",
                "target": "remaining_payments_ntd over (T, A+180]",
                "expected_n": (
                    cfg.raw["expected_counts"]["30"]["F"]
                    if p["id"] == "P9"
                    else cfg.raw["expected_counts"][str(p["landmark"])][p["population"]]
                ),
                **s,
            }
        )
    others = []
    for fam_list in (secondary_comparisons(), supplementary_h150_comparisons(), exploratory_comparisons(), survival_comparisons()):
        for c in fam_list:
            others.append({**c, **resolve_seed(c["label"], family=c["family"], cfg_bootstrap=bcfg)})

    hashes = {}
    for rel in (
        "configs/m4_freeze.json",
        "configs/m4_bootstrap_seeds.json",
        "configs/m5_a.json",
        "configs/m5_b.json",
        "configs/m5_c.json",
        "docs/local/specifications/m5_evaluation_protocol.md",
        "docs/local/specifications/m4_experimental_design.md",
        "artifacts/m5/a/final_refit_manifest.json",
        "artifacts/m5/a/historical_baselines.json",
        "artifacts/m5/b/prediction_freeze_manifest.json",
    ):
        p = cfg.repo_root / rel
        hashes[rel] = file_sha256(p) if p.exists() else None

    ho = {
        "partition": "held_out",
        "acquisition_window": ["2016-07-01", "2016-09-30"],
        "observation_end": "2017-03-31",
        "landmarks_days": [30, 60],
        "horizons": {"H180": 180, "H150_survival": 150, "H150_structured_monetary": 150},
    }
    return {
        "schema_version": "1.0",
        "milestone": "M5.C",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_before_outcome_access": True,
        "preflight_ok": bool(preflight["ok"]),
        "freeze": {
            "m5_b_manifest_sha256": preflight["manifest_digest"]["observed_sha256"],
            "owner_expected_sha256": cfg.raw["owner_expected_manifest_sha256"],
            "matches_owner_expected": preflight["manifest_digest"]["matches_owner_expected"],
            "protocol_and_config_sha256": hashes,
        },
        "held_out_contract": ho,
        "populations": {
            "F": "held_out ∧ landmark_within_observation ∧ monetary_label_mature (A+180 <= 2017-03-31); identical customers at L30 and L60",
            "R": "F ∧ survival_risk_set_eligible (point-in-time inclusive-active risk set)",
            "S": "R ∧ structured_comparator_eligible (point-in-time 30-day unambiguous plan)",
            "expected_counts": cfg.raw["expected_counts"],
            "eligibility_source": "frozen point-in-time flags only; never altered using outcomes or model errors",
            "nesting": "S ⊆ R ⊆ F at each landmark",
        },
        "outcome_rules": {
            "join": "one-to-one on (msno, landmark_days); row order never assumed",
            "missing_monetary_label": "fail loudly; no zero filling; no dropping; report coverage shortfall",
            "monetary_target_H180": "Y = sum of eligible payments with T < transaction_date <= A+180 (remaining_payments_ntd)",
            "monetary_target_H150": "Y150 = sum of eligible payments with T < transaction_date <= A+150 (int_payment_events)",
            "total_value": "V = P(L) + Y; V_hat = P(L) + Y_hat",
            "identities_checked": [
                "P(180) = P(L) + remaining_H180(L)",
                "remaining_H180(L) = remaining_H150(L) + payments in (A+150, A+180]",
                "identical F: remaining_H180(L30) = payments in (A+30, A+60] + remaining_H180(L60)",
            ],
            "survival_labels": (
                "M3.A label_residual_survival with observation cutoff 2017-03-31, grace 30 days applied once, "
                "survival horizon H150; Y(d) = 1[U > d] for events and 1[U >= d] for event-free/censored; "
                "residual day 0 included; unusable labels reported, not dropped silently"
            ),
            "scenario_labels": "S2a Z = 1[U > D], D = 150 - L; S2b interval k from observed U (retrospective, evaluation only)",
        },
        "projection": "scored = max(raw, 0) exactly as frozen; S2/S1/Hybrid predictions are nonnegative by construction",
        "primary_comparisons": primary,
        "non_primary_comparisons": others,
        "bootstrap": {
            "resampling_unit": "customer (paired; all models, outcomes and baselines of a sampled customer kept together)",
            "n_replicates": int(bcfg["n_replicates"]),
            "rng": "numpy.random.default_rng(seed); one integers(0, n, size=n) draw per replicate in sequence (M4.E procedure); batched draws consume the identical stream",
            "batch_size": int(bcfg["batch_size"]),
            "nominal_interval": {"type": "percentile", "quantiles": bcfg["nominal_ci"]},
            "bonferroni_interval": {
                "applies_to": "nine primary comparisons (P9: Delta_RMSE only)",
                "k": int(bcfg["bonferroni_k"]),
                "family_alpha": float(bcfg["family_alpha"]),
                "quantiles": bcfg["bonferroni_ci"],
                "definition": "alpha/(2k) and 1 - alpha/(2k) percentile quantiles of the same replicates",
            },
            "quantile_method": bcfg["quantile_method"],
            "se": "sample standard deviation of replicate statistics (ddof=1)",
            "invalid_replicates": "non-finite replicate statistics are excluded and counted; degenerate replicates (zero MSE) counted",
            "adaptive_replicates": False,
            "tail_sensitivity": bcfg["tail_sensitivity"],
            "delta_method_check": "first-order paired influence SE (M4.E targeted review) reported alongside bootstrap SE",
            "primary_seed_source": "configs/m4_bootstrap_seeds.json -> m5.seeds_by_label",
            "non_primary_seed_derivation": bcfg["non_primary_seed_derivation"],
            "uses_python_hash": False,
            "cross_landmark": "P9 joint customer resampling; skill baseline MSE (frozen B0 predictions) recomputed per replicate; fixed-baseline variant also reported",
        },
        "metrics": {
            "error": "e = prediction - actual",
            "rmse_mse_mae": "computed on scored predictions",
            "mse_skill": "1 - MSE(model)/MSE(frozen baseline predictions on the same held-out population): F->B0, R->B0-R, S H180->B0-S, S H150->B0-150",
            "aggregate": "sum predicted, sum actual, aggregate signed error, aggregate relative error (remaining and total value)",
            "cohort_wape": "sum over acquisition months |sum e| / sum actual (M4 monetary_metrics)",
            "survival": "mean daily Brier (days 0..D), terminal (H150) Brier, boundary-day Brier, monetary-exposure-weighted terminal Brier, H150 cumulative-churn ROC AUC, calibration-in-the-large and 10-bin reliability at residual day 0/H90/H120/H150, capture/lift at 5/10/20/30%",
            "value_capture": "share of actual remaining value captured by top fraction ranked by prediction; ties at the boundary receive fractional credit; random and perfect references",
            "calibration_monetary": "10 tie-preserving equal-mass groups by prediction (M4.E)",
        },
        "diagnostics": {
            "d3": "occurrence (Brier/AUC/log-loss/calibration) and amount diagnostics by F, R, S, F\\S; SSE change D2->D3 decomposed across S, R\\S, F\\R and S vs F\\S; bias identity q*m - Y = (q - Z)m + Z(m - Y)",
            "s2_decomposition": "Full vs Temporal (and KM) error decomposition with frozen regressors (m4.s2_decomp); entitlement bands and r=0 contribution; observed scenario strata",
            "expiration_at_landmark": "r = 0 vs r > 0 contribution tables (monetary and survival)",
            "plan_price": "corrected window (T, A+180] via int_payment_events with null-safe compares; overlapping, retrospective groups",
            "l30_vs_l60": "absolute MSE, RMSE, relative MSE reduction, baseline MSE, skill and skill change, target-scale and remaining-horizon change, log-MSE-ratio decomposition (baseline ratio vs relative skill)",
            "error_concentration": "top 1% and 5% absolute errors: share of SSE and of absolute error",
            "cohorts": "acquisition months 2016-07, 2016-08, 2016-09; aggregate cancellation check",
        },
        "hybrids": {
            "primary_survival_source": "Full",
            "temporal_km_variants": "reconstructible from frozen sensitivity files but not prespecified; not evaluated",
        },
        "validation_reconciliation": {
            "source": "artifacts/m4/e (validation, 1,000 replicates)",
            "materially_smaller_ratio": cfg.raw["validation_reconciliation"]["materially_smaller_ratio"],
            "classification_rules": {
                "supported_after_multiplicity": "same sign as validation and Bonferroni CI excludes 0 (primary only)",
                "directionally_consistent_nominal_only": "same sign and nominal CI excludes 0 (Bonferroni CI includes 0 for primary)",
                "directionally_consistent_inconclusive": "same sign point estimate; nominal CI includes 0",
                "inconclusive_opposite_sign_point": "opposite sign point estimate; nominal CI includes 0",
                "directional_reversal": "opposite sign and nominal CI excludes 0",
                "materially_smaller_flag": "same sign and |held-out| < ratio * |validation|",
            },
        },
        "out_of_scope": [
            "refit", "reselection", "recalibration", "new model families", "redefinition of primary comparisons",
            "held-out constant oracle (not prespecified)", "M5.D", "public documentation",
        ],
    }
