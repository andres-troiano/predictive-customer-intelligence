"""M4.C2 configuration loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.m4.config import M4C1Config, load_m4_c1_config


@dataclass(frozen=True)
class M4C2Config:
    repo_root: Path
    raw: dict[str, Any]
    c1: M4C1Config

    @property
    def m1c_landmarks_glob(self) -> str:
        return str(self.repo_root / self.raw["paths"]["m1c_landmarks_glob"])

    @property
    def interim_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["interim_dir"]

    @property
    def artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["artifacts_dir"]

    @property
    def c1_artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["c1_artifacts_dir"]

    @property
    def c1_interim_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["c1_interim_dir"]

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


def load_m4_c2_config(
    *,
    repo_root: Path | None = None,
    config_path: Path | None = None,
) -> M4C2Config:
    root = repo_root or find_repo_root(Path.cwd())
    path = config_path or (root / "configs" / "m4_c2.json")
    raw = json.loads(path.read_text())
    # Point a C1 config object at existing C1 artifact paths for diagnostics reuse.
    c1 = load_m4_c1_config(repo_root=root)
    # Override dirs to frozen C1 locations from c2 config
    c1_raw = dict(c1.raw)
    c1_raw["paths"] = dict(c1_raw["paths"])
    c1_raw["paths"]["artifacts_dir"] = raw["paths"]["c1_artifacts_dir"]
    c1_raw["paths"]["interim_dir"] = raw["paths"]["c1_interim_dir"]
    c1 = M4C1Config(repo_root=root, raw=c1_raw)
    return M4C2Config(repo_root=root, raw=raw, c1=c1)
