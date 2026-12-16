"""Configuration loading for M4.A."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M4AConfig:
    raw: dict[str, Any]
    repo_root: Path

    @property
    def m1a_duckdb(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1a_duckdb"]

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
    def m1b_episodes_parquet(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1b_episodes_parquet"]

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
    def excluded_partitions(self) -> tuple[str, ...]:
        return tuple(self.raw["analysis"]["excluded_partitions"])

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
    def expected_counts(self) -> dict[str, Any]:
        return dict(self.raw["analysis"]["expected_counts"])

    @property
    def percentiles(self) -> list[float]:
        return [float(x) for x in self.raw["analysis"]["percentiles"]]

    @property
    def concentration_fractions(self) -> list[float]:
        return [float(x) for x in self.raw["analysis"]["concentration_fractions"]]

    @property
    def high_value_quantiles(self) -> list[float]:
        return [float(x) for x in self.raw["analysis"]["high_value_quantiles"]]

    @property
    def payment_count_exact_bins(self) -> list[int]:
        return [int(x) for x in self.raw["analysis"]["payment_count_exact_bins"]]

    @property
    def top_exact_amounts(self) -> int:
        return int(self.raw["analysis"]["top_exact_amounts"])

    @property
    def skewness_convention(self) -> str:
        return str(self.raw["analysis"]["skewness_convention"])

    @property
    def concentration_tie_rule(self) -> str:
        return str(self.raw["analysis"]["concentration_tie_rule"])

    @property
    def resources(self) -> dict[str, Any]:
        return dict(self.raw.get("resources", {}))


def load_m4a_config(path: Path | None = None, repo_root: Path | None = None) -> M4AConfig:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m4a.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M4AConfig(raw=raw, repo_root=root)
