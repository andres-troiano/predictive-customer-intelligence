"""M5.A configuration loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M5AConfig:
    repo_root: Path
    raw: dict[str, Any]

    def path(self, key: str) -> Path:
        return self.repo_root / self.raw["paths"][key]

    def path_str(self, key: str) -> str:
        rel = self.raw["paths"][key]
        if "*" in rel:
            return str(self.repo_root / rel)
        return str(self.repo_root / rel)

    @property
    def interim_dir(self) -> Path:
        return self.path("interim_dir")

    @property
    def artifacts_dir(self) -> Path:
        return self.path("artifacts_dir")

    @property
    def landmarks_days(self) -> list[int]:
        return list(self.raw["landmarks_days"])

    @property
    def final_refit_cutoff(self) -> str:
        return str(self.raw["cutoffs"]["final_refit"])

    @property
    def resolved_selected(self) -> dict[str, Any]:
        return self.raw["resolved_selected"]

    @property
    def resources(self) -> dict[str, Any]:
        return self.raw.get("resources", {})

    def selected(self, family: str, landmark: int) -> dict[str, Any]:
        block = self.resolved_selected[family][str(landmark)]
        # Preserve explicit zeros; never substitute defaults for missing zeros.
        return dict(block)


def load_m5_a_config(
    *,
    repo_root: Path | None = None,
    config_path: Path | None = None,
) -> M5AConfig:
    root = repo_root or find_repo_root(Path.cwd())
    path = config_path or (root / "configs" / "m5_a.json")
    raw = json.loads(path.read_text())
    return M5AConfig(repo_root=root, raw=raw)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())
