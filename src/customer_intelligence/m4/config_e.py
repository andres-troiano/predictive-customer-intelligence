"""M4.E configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M4EConfig:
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


def load_m4_e_config(*, repo_root: Path | None = None, config_path: Path | None = None) -> M4EConfig:
    root = repo_root or find_repo_root(Path.cwd())
    path = config_path or (root / "configs" / "m4_e.json")
    raw = json.loads(path.read_text())
    return M4EConfig(repo_root=root, raw=raw)
