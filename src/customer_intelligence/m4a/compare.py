"""Train vs validation distributional difference summaries."""

from __future__ import annotations

from typing import Any


def _find_cell(cells: list[dict[str, Any]], partition: str, landmark: int, population: str):
    for c in cells:
        if (
            c.get("temporal_partition") == partition
            and int(c.get("landmark_days", -1)) == landmark
            and c.get("population") == population
        ):
            return c
    return None


def summarize_train_val_differences(
    *,
    target_cells: list[dict[str, Any]],
    frequency_cells: list[dict[str, Any]],
    horizon_cells: list[dict[str, Any]],
    lifecycle_cells: list[dict[str, Any]],
    stability_plan_price: list[dict[str, Any]],
    population_recon: dict[str, Any],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for landmark in (30, 60):
        for population in ("full_monetary", "structured"):
            tr = _find_cell(target_cells, "initial_train", landmark, population)
            va = _find_cell(target_cells, "validation", landmark, population)
            fr_tr = _find_cell(frequency_cells, "initial_train", landmark, population)
            fr_va = _find_cell(frequency_cells, "validation", landmark, population)
            hz_tr = _find_cell(horizon_cells, "initial_train", landmark, population)
            hz_va = _find_cell(horizon_cells, "validation", landmark, population)
            if not tr or not va:
                continue

            def _delta(a, b):
                if a is None or b is None:
                    return None
                return float(b) - float(a)

            rows.append(
                {
                    "landmark_days": landmark,
                    "population": population,
                    "mean_y_train": tr["all_y"]["mean"],
                    "mean_y_val": va["all_y"]["mean"],
                    "delta_mean_y_val_minus_train": _delta(tr["all_y"]["mean"], va["all_y"]["mean"]),
                    "frac_zero_train": tr["zero_positive"]["frac_zero"],
                    "frac_zero_val": va["zero_positive"]["frac_zero"],
                    "delta_frac_zero_pp": (
                        None
                        if tr["zero_positive"]["frac_zero"] is None
                        or va["zero_positive"]["frac_zero"] is None
                        else 100
                        * (va["zero_positive"]["frac_zero"] - tr["zero_positive"]["frac_zero"])
                    ),
                    "mean_y_positive_train": tr["positive_y"]["mean"],
                    "mean_y_positive_val": va["positive_y"]["mean"],
                    "mean_n_remaining_train": fr_tr["n_remaining_summary"]["mean"] if fr_tr else None,
                    "mean_n_remaining_val": fr_va["n_remaining_summary"]["mean"] if fr_va else None,
                    "share_tail_value_train": hz_tr.get("share_remaining_value_in_tail") if hz_tr else None,
                    "share_tail_value_val": hz_va.get("share_remaining_value_in_tail") if hz_va else None,
                    "frac_tail_positive_train": hz_tr.get("frac_tail_positive") if hz_tr else None,
                    "frac_tail_positive_val": hz_va.get("frac_tail_positive") if hz_va else None,
                }
            )

    # Structured eligibility from recon cells
    elig = []
    for cell in population_recon.get("cells", []):
        elig.append(
            {
                "temporal_partition": cell["temporal_partition"],
                "landmark_days": cell["landmark_days"],
                "n_full": cell["n_full"],
                "n_structured": cell["n_structured"],
                "structured_share_of_full": (
                    cell["n_structured"] / cell["n_full"] if cell["n_full"] else None
                ),
            }
        )

    # Lifecycle composition (active share)
    life_comp = []
    for c in lifecycle_cells:
        active = next(
            (g for g in c["by_lifecycle_state"] if g["group"] == "active"),
            None,
        )
        life_comp.append(
            {
                "temporal_partition": c["temporal_partition"],
                "landmark_days": c["landmark_days"],
                "active_share": active["share_customers"] if active else None,
                "states": [
                    {"state": g["group"], "share": g["share_customers"]}
                    for g in c["by_lifecycle_state"]
                ],
            }
        )

    return {
        "primary_contrasts": rows,
        "structured_eligibility": elig,
        "lifecycle_composition": life_comp,
        "plan_price_change_by_partition": stability_plan_price,
        "interpretation_guardrail": (
            "Differences are descriptive under chronological shift; not causal. "
            "Composition vs within-group effects are only partially separated here."
        ),
    }
