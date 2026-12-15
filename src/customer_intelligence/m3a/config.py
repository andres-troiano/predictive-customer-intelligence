"""Configuration loading for M3.A."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M3AConfig:
    raw: dict[str, Any]
    repo_root: Path

    @property
    def m1c_landmarks_glob(self) -> str:
        return str(self.repo_root / self.raw["paths"]["m1c_landmarks_glob"])

    @property
    def m1b_lifecycle_parquet(self) -> Path:
        return self.repo_root / self.raw["paths"]["m1b_lifecycle_parquet"]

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
    def grace_period_days(self) -> int:
        return int(self.raw["analysis"]["grace_period_days"])

    @property
    def survival_horizon_days(self) -> int:
        return int(self.raw["analysis"]["survival_horizon_days"])

    @property
    def landmarks(self) -> dict[int, int]:
        """Map landmark_days -> residual_max_day."""
        return {
            int(k): int(v["residual_max_day"])
            for k, v in self.raw["analysis"]["landmarks"].items()
        }

    @property
    def partition_cutoffs(self) -> dict[str, date]:
        return {
            name: date.fromisoformat(spec["observation_cutoff"])
            for name, spec in self.raw["analysis"]["partitions"].items()
        }

    @property
    def development_partitions(self) -> tuple[str, ...]:
        return tuple(self.raw["analysis"]["partitions"].keys())

    @property
    def held_out_partition(self) -> str:
        return str(self.raw["analysis"]["held_out_partition"])

    @property
    def predictor_allowlist(self) -> list[str]:
        return list(self.raw["analysis"]["predictor_allowlist"])

    @property
    def evaluation_residual_days(self) -> dict[int, list[int]]:
        return {
            int(k): [int(x) for x in v]
            for k, v in self.raw["analysis"]["evaluation_residual_days"].items()
        }

    @property
    def reconciliation_checks(self) -> dict[str, Any]:
        return dict(self.raw["reconciliation_checks"])

    @property
    def resources(self) -> dict[str, Any]:
        return dict(self.raw.get("resources", {}))

    def residual_max(self, landmark_days: int) -> int:
        return self.landmarks[int(landmark_days)]

    def observation_cutoff(self, partition: str) -> date:
        return self.partition_cutoffs[partition]


def load_m3a_config(path: Path | None = None, repo_root: Path | None = None) -> M3AConfig:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m3a.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M3AConfig(raw=raw, repo_root=root)
