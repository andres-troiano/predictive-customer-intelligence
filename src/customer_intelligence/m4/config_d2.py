"""M4.D2 configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m4.config import M4C1Config


@dataclass(frozen=True)
class M4D2Config:
    repo_root: Path
    raw: dict[str, Any]

    def path(self, key: str) -> Path:
        return self.repo_root / self.raw["paths"][key]

    @property
    def analysis(self) -> dict[str, Any]:
        return self.raw["analysis"]

    @property
    def landmarks_days(self) -> list[int]:
        return list(self.analysis["landmarks_days"])

    @property
    def resources(self) -> dict[str, Any]:
        return self.raw.get("resources", {})

    def as_c1_bridge(self) -> M4C1Config:
        raw = {
            "paths": {
                "m1c_landmarks_glob": self.raw["paths"]["m1c_landmarks_glob"],
                "m2_historical_baseline": "artifacts/m2/historical_baseline.json",
                "interim_dir": self.raw["paths"]["interim_dir"],
                "artifacts_dir": self.raw["paths"]["artifacts_dir"],
            },
            "analysis": {
                "development_partitions": self.analysis["development_partitions"],
                "landmarks_days": self.landmarks_days,
                "expected_counts": self.analysis["expected_counts"],
                "random_state": self.analysis["random_state"],
                "gb_learning_rate": self.analysis["gb_learning_rate"],
                "gb_max_bins": self.analysis["gb_max_bins"],
                "gb_grid": self.analysis["gb_grid"],
                "tie_rtol": self.analysis["tie_rtol"],
                "tie_atol": self.analysis["tie_atol"],
            },
            "resources": self.resources,
        }
        return M4C1Config(repo_root=self.repo_root, raw=raw)


def load_m4_d2_config(*, repo_root: Path | None = None, config_path: Path | None = None) -> M4D2Config:
    root = repo_root or find_repo_root(Path.cwd())
    path = config_path or (root / "configs" / "m4_d2.json")
    raw = json.loads(path.read_text())
    return M4D2Config(repo_root=root, raw=raw)
