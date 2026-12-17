"""Export allowlisted M5 aggregate JSON to chart-ready public figure data."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "m5_public_figures_v1"

ALLOWED_REL_PATHS = (
    "artifacts/m5/c/monetary_tables.json",
    "artifacts/m5/c/primary_comparisons.json",
    "artifacts/m5/c/diag_s2_decomposition.json",
    "artifacts/m5/c/validation_vs_heldout.json",
    "artifacts/m5/c/survival_evaluation.json",
    "artifacts/m5/d1/d1_transitions.json",
    "artifacts/m5/d1/d1_heterogeneity.json",
)

_FORBIDDEN_KEY_RE = re.compile(
    r"(^msno$|customer_id|bootstrap_draw|replicate|seed|cohort_aggregate|cohort_wape|/"
    r"\\|passwd|secret)",
    re.IGNORECASE,
)

# Descriptive labels for README-facing skill chart (B0 omitted: skill is 0 by definition)
DISPLAY_MODEL_SKILL = {
    "D1": "Ridge",
    "D2": "Direct boosting",
    "D3": "Two-part",
    "Hybrid-S2a": "Hybrid (binary)",
    "Hybrid-S2b": "Hybrid (intervals)",
}

_SKILL_MODELS = ("D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b")

_PRIMARY_ORDER_TOP = ("P1", "P5", "P9")
_PRIMARY_ORDER_BOTTOM = ("P2", "P3", "P4", "P6", "P7", "P8")

_SHORT_LABELS = {
    "P1": "P1  Day 30: Direct boosting − historical mean (F)",
    "P2": "P2  Day 30: Two-part − Direct boosting (F)",
    "P3": "P3  Day 30: S2a-Full − D2-R (R)",
    "P4": "P4  Day 30: S2b − S2a (R)",
    "P5": "P5  Day 60: Direct boosting − historical mean (F)",
    "P6": "P6  Day 60: Two-part − Direct boosting (F)",
    "P7": "P7  Day 60: S2a-Full − D2-R (R)",
    "P8": "P8  Day 60: S2b − S2a (R)",
    "P9": "P9  Direct boosting: Day 60 − Day 30 (F)",
}


def _load_allowlisted(repo_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rel in ALLOWED_REL_PATHS:
        if not rel.startswith("artifacts/m5/"):
            raise ValueError(f"disallowed artifact path: {rel}")
        path = repo_root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as f:
            out[rel] = json.load(f)
    return out


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            if _FORBIDDEN_KEY_RE.search(str(k)):
                continue
            clean[k] = _sanitize(v)
        return clean
    if isinstance(obj, list):
        return [_sanitize(x) for x in obj]
    if isinstance(obj, str) and ("/" in obj or "\\" in obj) and len(obj) > 80:
        return None
    return obj


def _mse_skill_row(monetary: dict[str, Any], landmark: int) -> list[dict[str, Any]]:
    block = monetary[str(landmark)]["F_H180"]
    by_model = {r["model"]: r for r in block["rows"]}
    rows = []
    for model in _SKILL_MODELS:
        r = by_model[model]
        rows.append(
            {
                "model_key": model,
                "display_name": DISPLAY_MODEL_SKILL[model],
                "mse_skill": float(r["mse_skill"]),
                "mse_skill_percent": float(r["mse_skill"]) * 100.0,
            }
        )
    return rows


def _commercial_transitions(d1_transitions: dict[str, Any]) -> list[dict[str, Any]]:
    held = d1_transitions["heldout"]["landmarks"]
    rows = []
    for lm in (30, 60):
        g = held[str(lm)]["exclusive"]["D2"]["groups"]["any_plan_or_price_change"]
        rows.append(
            {
                "landmark": lm,
                "customer_share_percent": round(float(g["share"]) * 100, 1),
                "sse_share_percent": round(float(g["share_sse"]) * 100, 1),
                "signed_bias_share_percent": round(
                    float(g["signed_share_of_aggregate_bias"]) * 100, 1
                ),
                "n_group": int(g["n"]),
            }
        )
    return rows


def _primary_forest(primary: dict[str, Any]) -> dict[str, Any]:
    by_id = {p["id"]: p for p in primary["pairwise"]}
    p9 = primary["cross_landmark"]
    if p9.get("id") != "P9":
        raise KeyError("expected cross_landmark id P9")

    def _row(pid: str) -> dict[str, Any]:
        if pid == "P9":
            stat = p9["statistics"]["delta_rmse_L60_minus_L30"]
            return {
                "id": pid,
                "short_label": _SHORT_LABELS[pid],
                "point": float(stat["point"]),
                "bonferroni_ci_low": float(stat["bonferroni_ci_low"]),
                "bonferroni_ci_high": float(stat["bonferroni_ci_high"]),
            }
        p = by_id[pid]
        return {
            "id": pid,
            "short_label": _SHORT_LABELS[pid],
            "point": float(p["point"]),
            "bonferroni_ci_low": float(p["bonferroni_ci_low"]),
            "bonferroni_ci_high": float(p["bonferroni_ci_high"]),
        }

    return {
        "estimand_note": "ΔRMSE (NTD); negative favors first model in each comparison label",
        "panel_top_ids": list(_PRIMARY_ORDER_TOP),
        "panel_bottom_ids": list(_PRIMARY_ORDER_BOTTOM),
        "comparisons": [_row(pid) for pid in _PRIMARY_ORDER_TOP + _PRIMARY_ORDER_BOTTOM],
    }


def _s2a_decomposition(
    validation_findings: dict[str, Any], diag_s2: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for lm in (30, 60):
        val_src = validation_findings[str(lm)]["S2a_full_minus_temporal"]["validation"]
        held_src = diag_s2[str(lm)]["S2a"]["full_minus_temporal"]
        for split, src in (("validation", val_src), ("heldout", held_src)):
            if split == "validation":
                a, b, dm = float(src["A"]), float(src["B"]), float(src["Delta_MSE"])
            else:
                a = float(src["A_prob_squared_diff"])
                b = float(src["B_cross_compensation"])
                dm = float(src["Delta_MSE"])
            rows.append(
                {
                    "landmark": lm,
                    "split": split,
                    "A_prob_squared_diff": a,
                    "B_cross_term": b,
                    "Delta_MSE": dm,
                    "units": "NTD²",
                }
            )
    return rows


def _segment_heterogeneity(d1_het: dict[str, Any]) -> dict[str, Any]:
    held = d1_het["heldout"]["landmarks"]
    segment_keys = ("S", "R_minus_S", "F_minus_R")
    segment_labels = {"S": "S", "R_minus_S": "R∖S", "F_minus_R": "F∖R"}
    contrasts_out = []
    for lm in (30, 60):
        contrasts = held[str(lm)]["contrasts"]["F"]
        for contrast_name in ("D3 vs D2", "Hybrid-S2a vs D2"):
            c = contrasts[contrast_name]
            parts = []
            for key in segment_keys:
                p = c["parts"][key]
                parts.append(
                    {
                        "segment_key": key,
                        "segment_label": segment_labels[key],
                        "n": int(p["n"]),
                        "population_share": float(p["share_of_population"]),
                        "sse_improvement_ntd2": float(p["sse_improvement"]),
                        "sse_improvement_million_ntd2": float(p["sse_improvement"])
                        / 1e6,
                    }
                )
            contrasts_out.append(
                {
                    "landmark": lm,
                    "contrast": contrast_name,
                    "sse_improvement_total_ntd2": float(c["sse_improvement_total"]),
                    "sse_improvement_total_million_ntd2": float(c["sse_improvement_total"])
                    / 1e6,
                    "parts": parts,
                }
            )
    return {"segments": contrasts_out, "sse_convention": d1_het["heldout"]["sse_convention"]}


def _targeting_capture(entries: list[dict[str, Any]], fractions: tuple[float, ...]) -> list[dict[str, Any]]:
    by_frac = {float(e["fraction"]): e for e in entries}
    return [
        {
            "target_fraction": frac,
            "capture": float(by_frac[frac]["capture"]),
            "capture_percent": float(by_frac[frac]["capture"]) * 100.0,
        }
        for frac in fractions
    ]


def _survival_ranking_calibration(survival: dict[str, Any]) -> dict[str, Any]:
    by_lm = survival["by_landmark"]
    out = []
    for lm in (30, 60):
        full = by_lm[str(lm)]["sources"]["full"]
        h150_targeting = full["targeting"]["H150"]
        h150_cal = full["checkpoints"]["H150"]
        cal = h150_cal["calibration_in_the_large"]
        out.append(
            {
                "landmark": lm,
                "model": "Full",
                "h150_targeting": {
                    "full": _targeting_capture(h150_targeting, (0.1, 0.2)),
                    "random_reference": [
                        {"target_fraction": 0.1, "capture_percent": 10.0},
                        {"target_fraction": 0.2, "capture_percent": 20.0},
                    ],
                },
                "h150_calibration_in_the_large": {
                    "mean_predicted_survival": float(cal["mean_predicted_survival"]),
                    "observed_survival": float(cal["observed_survival"]),
                    "signed_gap": float(cal["signed_gap"]),
                    "signed_gap_pp": float(cal["signed_gap_pp"]),
                },
            }
        )
    return {"landmarks": out}


def _experimental_timeline() -> dict[str, Any]:
    return {
        "description": (
            "Acquisition-age schematic through day 180. An effective churn event at "
            "age t requires 30 subsequent days for confirmation; the 150–180 band "
            "illustrates confirmation for the latest H150-eligible event (not that "
            "grace applies only at day 150)."
        ),
        "customer_age_axis_max": 180,
        "tick_ages": [0, 30, 60, 90, 120, 150, 180],
        "confirmation_window": {"start_age": 150, "end_age": 180},
        "rows": [
            {
                "landmark": 30,
                "observed_through_age": 30,
                "payments_start_exclusive": 30,
                "payments_horizon_age": 180,
                "survival_horizon_age": 150,
            },
            {
                "landmark": 60,
                "observed_through_age": 60,
                "payments_start_exclusive": 60,
                "payments_horizon_age": 180,
                "survival_horizon_age": 150,
            },
        ],
        "grace_days_after_event": 30,
    }


def build_figure_data(sources: dict[str, Any]) -> dict[str, Any]:
    monetary = sources["artifacts/m5/c/monetary_tables.json"]
    primary = sources["artifacts/m5/c/primary_comparisons.json"]
    diag_s2 = sources["artifacts/m5/c/diag_s2_decomposition.json"]
    validation = sources["artifacts/m5/c/validation_vs_heldout.json"]
    survival = sources["artifacts/m5/c/survival_evaluation.json"]
    d1_transitions = sources["artifacts/m5/d1/d1_transitions.json"]
    d1_het = sources["artifacts/m5/d1/d1_heterogeneity.json"]

    payload = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "source_artifacts": [p.replace("artifacts/", "") for p in ALLOWED_REL_PATHS],
            "note": "Curated aggregates only; no customer-level rows or bootstrap draws.",
        },
        "commercial_transition_shares": _commercial_transitions(d1_transitions),
        "experimental_timeline": _experimental_timeline(),
        "heldout_mse_skill_F": {
            "baseline": "historical mean (B0)",
            "landmarks": {
                "30": _mse_skill_row(monetary, 30),
                "60": _mse_skill_row(monetary, 60),
            },
        },
        "primary_delta_rmse_forest": _primary_forest(primary),
        "s2a_full_minus_temporal_decomp": _s2a_decomposition(
            validation["findings"], diag_s2
        ),
        "segment_sse_contributions": _segment_heterogeneity(d1_het),
        "survival_ranking_calibration_heldout": _survival_ranking_calibration(survival),
    }
    return _sanitize(payload)


def write_data_dictionary(path: Path) -> None:
    text = """# Public figure data dictionary (M5.D2c)

Source bundle: `artifacts/public_figures/figure_data.json` (schema `m5_public_figures_v1`).

## Sections

| Key | Description |
|-----|-------------|
| `commercial_transition_shares` | Held-out D2 plan/price-change group: customer %, SSE %, signed underprediction share % at Day 30/60. |
| `experimental_timeline` | Acquisition-age windows through day 180; survival to 150; confirmation band 150–180 for latest eligible event. |
| `heldout_mse_skill_F` | Population F, H180: MSE skill vs historical mean (B0 omitted; skill 0 by definition). |
| `primary_delta_rmse_forest` | Primary pairwise ΔRMSE (NTD) with Bonferroni CI; negative favors first model in label. |
| `s2a_full_minus_temporal_decomp` | S2a Full−Temporal decomposition: A (prob² diff), B (cross term), ΔMSE (NTD²); validation from `validation_vs_heldout.findings`, held-out from `diag_s2_decomposition`. |
| `segment_sse_contributions` | D3 vs D2 and Hybrid-S2a vs D2 signed SSE improvement by S / R∖S / F∖R (NTD² and millions NTD²). |
| `survival_ranking_calibration_heldout` | Held-out Full survival on R: H150 churn capture @10%/@20% vs random; H150 calibration-in-the-large. |

## Conventions

- Monetary SSE improvement: positive favors the first model in each contrast label (see `sse_convention` in segment block).
- Survival capture: fraction of cumulative H150 churn events captured in top decile/ventile of predicted risk.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def export_public_figure_data(
    repo_root: Path,
    *,
    figure_data_path: Path | None = None,
    data_dictionary_path: Path | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    figure_data_path = figure_data_path or (
        repo_root / "artifacts" / "public_figures" / "figure_data.json"
    )
    data_dictionary_path = data_dictionary_path or (
        repo_root / "artifacts" / "public_figures" / "data_dictionary.md"
    )

    sources = _load_allowlisted(repo_root)
    payload = build_figure_data(sources)

    figure_data_path.parent.mkdir(parents=True, exist_ok=True)
    with figure_data_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    write_data_dictionary(data_dictionary_path)

    return {
        "ok": True,
        "figure_data_path": str(figure_data_path.relative_to(repo_root)),
        "data_dictionary_path": str(data_dictionary_path.relative_to(repo_root)),
        "schema_version": SCHEMA_VERSION,
    }