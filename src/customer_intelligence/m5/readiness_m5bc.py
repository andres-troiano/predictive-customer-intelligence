"""Document M5.B / M5.C interfaces without executing held-out stages."""

from __future__ import annotations

from typing import Any

from customer_intelligence.m4.io_util import write_json
from customer_intelligence.m5.config import M5AConfig, load_json


def build_m5bc_readiness(cfg: M5AConfig) -> dict[str, Any]:
    freeze = load_json(cfg.path("m4_freeze"))
    seeds = load_json(cfg.path("m4_bootstrap_seeds"))
    doc = {
        "status": "documented_not_executed",
        "m5_a_complete_required": True,
        "m5_b": {
            "purpose": "Blinded point-in-time held-out prediction generation and freezing",
            "requirements": [
                "Construct held-out landmark features with original acquisition windows and PIT contracts",
                "Filter held-out at earliest data-access boundary; never read held-out outcomes during scoring",
                "Apply frozen M5.A preprocessors and models only",
                "Generate survival curves from refitted KM/Temporal/Full without outcome access",
                "Marginalize S2a/S2b using Full (primary) and Temporal/KM (sensitivity) with frozen regressors",
                "Build S1-KM/Temporal/Full and Hybrid-S2a/S2b from frozen components",
                "Persist immutable prediction tables keyed by (msno, landmark_days) with checksums",
                "Validate keys, coverage, probability integrity without using held-out labels for tuning",
            ],
            "prediction_families": freeze.get("model_inventory_m5"),
            "explicitly_not_done_in_m5_a": [
                "held_out inspection",
                "held_out prediction generation",
                "held_out evaluation",
            ],
        },
        "m5_c": {
            "purpose": "Held-out outcome evaluation, inference, and diagnostics",
            "requirements": [
                "Join held-out outcomes to frozen predictions by (msno, landmark_days) only after M5.B freeze",
                "Nine frozen primary comparisons from freeze.primary_comparisons",
                "10000-replicate paired customer bootstrap using configs/m4_bootstrap_seeds.json m5 seeds",
                "Nominal percentile 95% CIs plus Bonferroni-adjusted intervals at 1-0.05/9",
                "Frozen secondary and sensitivity diagnostics (S1 triples, Temporal/KM S2, hybrids)",
                "Corrected H180 commercial-transition definitions: window (landmark_date, A+180], int_payment_events, null-safe list-price/plan-days compares",
            ],
            "bootstrap": freeze.get("bootstrap"),
            "m5_seed_block": seeds.get("m5"),
            "primary_comparisons": freeze.get("primary_comparisons"),
        },
        "m5_d": {
            "purpose": "Scientific interpretation and publication (not authorized here)",
        },
    }
    write_json(cfg.artifacts_dir / "m5bc_readiness.json", doc)
    return doc
