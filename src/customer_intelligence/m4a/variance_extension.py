"""Conditional and three-component variance decompositions for M4.A extension."""

from __future__ import annotations

from typing import Any

import duckdb

from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.distributions import _load_cell
from customer_intelligence.m4a.stats import (
    three_component_variance_decomposition,
    variance_decomposition_by_count,
)


def run_variance_extension(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            for population in ("full_monetary", "structured"):
                df = _load_cell(con, partition, landmark, population)
                y = df["y"].to_numpy(dtype=float)
                n_rem = df["n_remaining"].to_numpy(dtype=int)
                three = three_component_variance_decomposition(y, n_rem)
                pos = n_rem > 0
                pos_only = (
                    variance_decomposition_by_count(y[pos], n_rem[pos])
                    if pos.any()
                    else {
                        "n": 0,
                        "mean_y": None,
                        "var_y": None,
                        "var_between": None,
                        "var_within": None,
                        "frac_between": None,
                        "reconciles": True,
                    }
                )
                cells.append(
                    {
                        "temporal_partition": partition,
                        "landmark_days": landmark,
                        "population": population,
                        "n_customers": int(len(df)),
                        "positive_only": {
                            "n_positive": int(pos.sum()),
                            "mean_y": pos_only.get("mean_y"),
                            "var_y": pos_only.get("var_y"),
                            "var_between": pos_only.get("var_between"),
                            "var_within": pos_only.get("var_within"),
                            "frac_between": pos_only.get("frac_between"),
                            "reconciles": pos_only.get("reconciles"),
                        },
                        "three_component": {
                            k: v
                            for k, v in three.items()
                            if k != "positive_only_decomposition"
                        },
                        "note": (
                            "N is retrospective. Component A isolates zero-vs-positive "
                            "variation; B/C are q-scaled positive-count terms."
                        ),
                    }
                )
    return {
        "cells": cells,
        "identity": (
            "Var(Y)=Var(E[Y|Z])+q*Var(E[Y|N]|Z=1)+q*E[Var(Y|N)|Z=1], Z=1[N>0]"
        ),
    }
