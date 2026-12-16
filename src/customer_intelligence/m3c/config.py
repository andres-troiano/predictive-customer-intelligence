"""Configuration loading for M3.C."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M3CConfig:
    raw: dict[str, Any]
    repo_root: Path

    def _p(self, key: str) -> Path:
        return self.repo_root / self.raw["paths"][key]

    @property
    def m3a_customers(self) -> Path:
        return self._p("m3a_customers")

    @property
    def m3a_artifacts_dir(self) -> Path:
        return self._p("m3a_artifacts_dir")

    @property
    def m3a_validation_eval(self) -> Path:
        return self._p("m3a_validation_eval")

    def m3a_km_path(self, landmark: int) -> Path:
        pattern = self.raw["paths"]["m3a_km_pattern"]
        return self.repo_root / pattern.format(landmark=landmark)

    @property
    def m3b_interim_dir(self) -> Path:
        return self._p("m3b_interim_dir")

    @property
    def m3b_artifacts_dir(self) -> Path:
        return self._p("m3b_artifacts_dir")

    @property
    def m3b_primary_results(self) -> Path:
        return self._p("m3b_primary_results")

    @property
    def m1c_landmarks_glob(self) -> str:
        return str(self.repo_root / self.raw["paths"]["m1c_landmarks_glob"])

    @property
    def artifacts_dir(self) -> Path:
        return self._p("artifacts_dir")

    @property
    def figures_dir(self) -> Path:
        return self._p("figures_dir")

    @property
    def private_artifacts_dir(self) -> Path:
        return self._p("private_artifacts_dir")

    @property
    def analysis(self) -> dict[str, Any]:
        return dict(self.raw["analysis"])

    @property
    def landmarks(self) -> dict[int, int]:
        return {
            int(k): int(v["residual_max_day"])
            for k, v in self.raw["analysis"]["landmarks"].items()
        }

    def residual_max(self, landmark: int) -> int:
        return self.landmarks[int(landmark)]

    def selected_C(self, landmark: int, spec: str) -> float:
        return float(self.raw["analysis"]["selected_C"][str(landmark)][spec])

    def calibration_checkpoints(self, landmark: int) -> dict[str, int]:
        return {
            k: int(v)
            for k, v in self.raw["analysis"]["calibration_checkpoints"][str(landmark)].items()
        }


def load_m3c_config(path: Path | None = None, repo_root: Path | None = None) -> M3CConfig:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m3c.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M3CConfig(raw=raw, repo_root=root)
