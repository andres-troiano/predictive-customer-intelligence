"""M4.C1 configuration loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M4C1Config:
    repo_root: Path
    raw: dict[str, Any]

    @property
    def m1c_landmarks_glob(self) -> str:
        rel = self.raw["paths"]["m1c_landmarks_glob"]
        return str(self.repo_root / rel)

    @property
    def m2_historical_baseline(self) -> Path:
        return self.repo_root / self.raw["paths"]["m2_historical_baseline"]

    @property
    def interim_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["interim_dir"]

    @property
    def artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["artifacts_dir"]

    @property
    def analysis(self) -> dict[str, Any]:
        return self.raw["analysis"]

    @property
    def landmarks_days(self) -> list[int]:
        return list(self.analysis["landmarks_days"])

    @property
    def random_state(self) -> int:
        return int(self.analysis["random_state"])

    @property
    def resources(self) -> dict[str, Any]:
        return self.raw.get("resources", {})


def load_m4_c1_config(
    *,
    repo_root: Path | None = None,
    config_path: Path | None = None,
) -> M4C1Config:
    root = repo_root or find_repo_root(Path.cwd())
    path = config_path or (root / "configs" / "m4_c1.json")
    raw = json.loads(path.read_text())
    return M4C1Config(repo_root=root, raw=raw)
