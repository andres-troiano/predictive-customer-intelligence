"""Configuration loading for M1.C."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M1CConfig:
    raw: dict[str, Any]
    repo_root: Path

    @property
    def m1a_duckdb(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1a_duckdb"]

    @property
    def m1b_duckdb(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1b_duckdb"]

    @property
    def interim_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["interim_dir"]

    @property
    def artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["artifacts_dir"]

    @property
    def private_artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["private_artifacts_dir"]

    @property
    def duckdb_path(self) -> Path:
        return self.repo_root / self.raw["paths"]["duckdb_path"]

    @property
    def m1b_artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1b_artifacts_dir"]

    @property
    def observation_end(self) -> date:
        return date.fromisoformat(self.raw["provenance"]["documented_observation_end"])

    @property
    def grace_period_days(self) -> int:
        return int(self.raw["lifecycle"]["grace_period_days"])

    @property
    def expire_valid_min(self) -> date:
        return date.fromisoformat(self.raw["lifecycle"]["expire_valid_min"])

    @property
    def expire_valid_max(self) -> date:
        return date.fromisoformat(self.raw["lifecycle"]["expire_valid_max"])

    @property
    def landmarks_days(self) -> list[int]:
        return [int(x) for x in self.raw["lifecycle"]["landmarks_days"]]

    @property
    def horizon_days(self) -> int:
        return int(self.raw["lifecycle"]["horizon_days"])

    @property
    def survival_horizon_days(self) -> int:
        return int(self.raw["lifecycle"]["survival_horizon_days"])

    @property
    def temporal(self) -> dict[str, Any]:
        return dict(self.raw["temporal_protocol"])

    @property
    def m1a_invariants(self) -> dict[str, Any]:
        return dict(self.raw["m1a_invariants"])

    @property
    def m1b_invariants(self) -> dict[str, Any]:
        return dict(self.raw["m1b_invariants"])

    @property
    def resources(self) -> dict[str, Any]:
        return dict(self.raw.get("resources", {}))


def load_m1c_config(path: Path | None = None, repo_root: Path | None = None) -> M1CConfig:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m1c.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M1CConfig(raw=raw, repo_root=root)
