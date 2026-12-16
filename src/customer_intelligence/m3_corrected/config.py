"""Configuration for the corrected M3 experiment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M3CorrectedConfig:
    raw: dict[str, Any]
    repo_root: Path

    def _p(self, key: str) -> Path:
        return self.repo_root / self.raw["paths"][key]

    @property
    def analysis(self) -> dict[str, Any]:
        return dict(self.raw["analysis"])

    @property
    def predictors(self) -> dict[str, Any]:
        return dict(self.raw["predictors"])

    @property
    def m3a_customers(self) -> Path:
        return self._p("m3a_customers")

    def m3a_km_path(self, landmark: int) -> Path:
        return self.repo_root / self.raw["paths"]["m3a_km_pattern"].format(landmark=landmark)

    @property
    def m3b_interim_dir(self) -> Path:
        """Historical M3.B interim dir (optional; comparison mode only)."""
        return self._p("m3b_interim_dir")

    @property
    def m3b_primary_results(self) -> Path:
        """Historical M3.B primary metrics (optional; comparison mode only)."""
        return self._p("m3b_primary_results")

    @property
    def m1c_landmarks_glob(self) -> str:
        return str(self.repo_root / self.raw["paths"]["m1c_landmarks_glob"])

    @property
    def numerical_review_dir(self) -> Path:
        """Historical numerical-review aggregates (optional; comparison mode only)."""
        return self._p("numerical_review_dir")

    @property
    def artifacts_dir(self) -> Path:
        return self._p("artifacts_dir")

    @property
    def figures_dir(self) -> Path:
        return self._p("figures_dir")

    @property
    def interim_dir(self) -> Path:
        return self._p("interim_dir")

    @property
    def private_artifacts_dir(self) -> Path:
        return self._p("private_artifacts_dir")

    @property
    def landmarks(self) -> dict[int, int]:
        return {
            int(k): int(v["residual_max_day"])
            for k, v in self.raw["analysis"]["landmarks"].items()
        }

    def residual_max(self, landmark: int) -> int:
        return self.landmarks[int(landmark)]

    @property
    def regularization_C(self) -> list[float]:
        return [float(x) for x in self.raw["analysis"]["regularization_C"]]


def load_m3_corrected_config(
    path: Path | None = None, repo_root: Path | None = None
) -> M3CorrectedConfig:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m3_corrected.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M3CorrectedConfig(raw=raw, repo_root=root)
