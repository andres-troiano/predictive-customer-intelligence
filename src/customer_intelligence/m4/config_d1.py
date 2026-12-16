"""M4.D1 configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m4.config import M4C1Config


@dataclass(frozen=True)
class M4D1Config:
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
        """C1-shaped config for shared loaders (landmarks glob + expected S counts)."""
        expected = {
            "initial_train": {
                "30": {"F": 51418, "R": 50210, "S": 28881},
                "60": {"F": 51418, "R": 43008, "S": 20111},
            },
            "validation": {
                "30": {"F": 63921, "R": 62973, "S": 56571},
                "60": {"F": 63921, "R": 55224, "S": 48208},
            },
        }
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
                "expected_counts": expected,
                "random_state": self.analysis["random_state"],
            },
            "resources": self.resources,
        }
        return M4C1Config(repo_root=self.repo_root, raw=raw)


def load_m4_d1_config(*, repo_root: Path | None = None, config_path: Path | None = None) -> M4D1Config:
    root = repo_root or find_repo_root(Path.cwd())
    path = config_path or (root / "configs" / "m4_d1.json")
    raw = json.loads(path.read_text())
    return M4D1Config(repo_root=root, raw=raw)
