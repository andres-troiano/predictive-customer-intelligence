"""Configuration loading for M2."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M2Config:
    raw: dict[str, Any]
    repo_root: Path

    @property
    def m1a_duckdb(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1a_duckdb"]

    @property
    def m1b_duckdb(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1b_duckdb"]

    @property
    def m1c_landmarks_glob(self) -> str:
        return str(self.repo_root / self.raw["paths"]["m1c_landmarks_glob"])

    @property
    def m1b_lifecycle_parquet(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1b_lifecycle_parquet"]

    @property
    def m1b_entitlement_parquet(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1b_entitlement_parquet"]

    @property
    def interim_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["interim_dir"]

    @property
    def artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["artifacts_dir"]

    @property
    def figures_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["figures_dir"]

    @property
    def private_artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["private_artifacts_dir"]

    @property
    def observation_end(self) -> date:
        return date.fromisoformat(self.raw["provenance"]["documented_observation_end"])

    @property
    def development_partitions(self) -> tuple[str, ...]:
        return tuple(self.raw["analysis"]["development_partitions"])

    @property
    def held_out_partition(self) -> str:
        return str(self.raw["analysis"]["held_out_partition"])

    @property
    def grace_period_days(self) -> int:
        return int(self.raw["analysis"]["grace_period_days"])

    @property
    def horizon_days(self) -> int:
        return int(self.raw["analysis"]["horizon_days"])

    @property
    def survival_horizon_days(self) -> int:
        return int(self.raw["analysis"]["survival_horizon_days"])

    @property
    def landmarks_days(self) -> list[int]:
        return [int(x) for x in self.raw["analysis"]["landmarks_days"]]

    @property
    def cohort_age_grid_days(self) -> list[int]:
        return [int(x) for x in self.raw["analysis"]["cohort_age_grid_days"]]

    @property
    def initial_fitting_date(self) -> date:
        return date.fromisoformat(self.raw["analysis"]["initial_fitting_date"])

    @property
    def selection_date(self) -> date:
        return date.fromisoformat(self.raw["analysis"]["selection_date"])

    @property
    def km_confidence_level(self) -> float:
        return float(self.raw["analysis"]["km_confidence_level"])

    @property
    def time_encoding(self) -> dict[str, Any]:
        return dict(self.raw["analysis"]["time_encoding"])

    @property
    def resources(self) -> dict[str, Any]:
        return dict(self.raw.get("resources", {}))


def load_m2_config(path: Path | None = None, repo_root: Path | None = None) -> M2Config:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m2.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M2Config(raw=raw, repo_root=root)
