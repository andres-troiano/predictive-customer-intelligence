"""M5.B configuration loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M5BConfig:
    repo_root: Path
    raw: dict[str, Any]

    def path(self, key: str) -> Path:
        return self.repo_root / self.raw["paths"][key]

    @property
    def interim_dir(self) -> Path:
        return self.path("interim_dir")

    @property
    def artifacts_dir(self) -> Path:
        return self.path("artifacts_dir")

    @property
    def landmarks_days(self) -> list[int]:
        return list(self.raw["held_out"]["landmarks_days"])

    @property
    def resources(self) -> dict[str, Any]:
        return self.raw.get("resources", {})


def load_m5_b_config(
    *,
    repo_root: Path | None = None,
    config_path: Path | None = None,
) -> M5BConfig:
    root = repo_root or find_repo_root(Path.cwd())
    path = config_path or (root / "configs" / "m5_b.json")
    return M5BConfig(repo_root=root, raw=json.loads(path.read_text()))
