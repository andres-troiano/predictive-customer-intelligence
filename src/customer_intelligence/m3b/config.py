"""Configuration loading for M3.B."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M3BConfig:
    raw: dict[str, Any]
    repo_root: Path

    @property
    def m3a_customers(self) -> Path:
        return self.repo_root / self.raw["paths"]["m3a_customers"]

    @property
    def m3a_artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["m3a_artifacts_dir"]

    @property
    def m3a_validation_eval(self) -> Path:
        return self.repo_root / self.raw["paths"]["m3a_validation_eval"]

    def m3a_km_path(self, landmark: int) -> Path:
        pattern = self.raw["paths"]["m3a_km_pattern"]
        return self.repo_root / pattern.format(landmark=landmark)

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
    def landmarks(self) -> dict[int, int]:
        return {
            int(k): int(v["residual_max_day"])
            for k, v in self.raw["analysis"]["landmarks"].items()
        }

    @property
    def regularization_C(self) -> list[float]:
        return [float(x) for x in self.raw["analysis"]["regularization_C"]]

    @property
    def evaluation_residual_days(self) -> dict[int, list[int]]:
        return {
            int(k): [int(x) for x in v]
            for k, v in self.raw["analysis"]["evaluation_residual_days"].items()
        }

    @property
    def held_out_partition(self) -> str:
        return str(self.raw["analysis"]["held_out_partition"])

    @property
    def structural_zero_hazard(self) -> bool:
        return bool(self.raw["analysis"]["structural_zero_hazard"])

    @property
    def predictors(self) -> dict[str, Any]:
        return dict(self.raw["predictors"])

    def residual_max(self, landmark: int) -> int:
        return self.landmarks[int(landmark)]

    def observation_cutoff(self, partition: str) -> date:
        return date.fromisoformat(
            self.raw["analysis"]["partitions"][partition]["observation_cutoff"]
        )


def load_m3b_config(path: Path | None = None, repo_root: Path | None = None) -> M3BConfig:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m3b.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M3BConfig(raw=raw, repo_root=root)
