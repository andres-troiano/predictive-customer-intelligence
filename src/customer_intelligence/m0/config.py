"""Configuration loading for the M0 audit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def find_repo_root(start: Path | None = None) -> Path:
    """Walk parents until pyproject.toml is found."""
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError("Could not locate repository root (pyproject.toml).")


@dataclass(frozen=True)
class M0Config:
    raw: dict[str, Any]
    repo_root: Path

    @property
    def raw_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["raw_dir"]

    @property
    def interim_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["interim_dir"]

    @property
    def artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["artifacts_dir"]

    @property
    def private_artifacts_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["private_artifacts_dir"]

    @property
    def required_files(self) -> list[str]:
        return list(self.raw["required_files"])

    @property
    def optional_files(self) -> list[str]:
        return list(self.raw.get("optional_files", []))

    @property
    def provenance(self) -> dict[str, Any]:
        return dict(self.raw["provenance"])

    @property
    def audit(self) -> dict[str, Any]:
        return dict(self.raw["audit"])


def load_config(path: Path | None = None, repo_root: Path | None = None) -> M0Config:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m0.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M0Config(raw=raw, repo_root=root)
