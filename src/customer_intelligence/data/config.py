"""Configuration loading for M1.A source normalization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_intelligence.m0.config import find_repo_root


@dataclass(frozen=True)
class M1AConfig:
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
    def dbt_project_dir(self) -> Path:
        return self.repo_root / self.raw["paths"]["dbt_project_dir"]

    @property
    def duckdb_path(self) -> Path:
        return self.repo_root / self.raw["paths"]["duckdb_path"]

    @property
    def required_files(self) -> list[str]:
        return list(self.raw["required_files"])

    @property
    def expected_source_identity(self) -> dict[str, dict[str, Any]]:
        return dict(self.raw["expected_source_identity"])

    @property
    def provenance(self) -> dict[str, Any]:
        return dict(self.raw["provenance"])

    @property
    def contracts(self) -> dict[str, Any]:
        return dict(self.raw["contracts"])

    @property
    def m0_reconciliation_targets(self) -> dict[str, Any]:
        return dict(self.raw["m0_reconciliation_targets"])

    @property
    def resources(self) -> dict[str, Any]:
        return dict(self.raw.get("resources", {}))

    @property
    def transactions_parquet(self) -> Path:
        return self.interim_dir / "transactions_raw.parquet"

    @property
    def members_parquet(self) -> Path:
        return self.interim_dir / "members_raw.parquet"

    @property
    def source_manifest_path(self) -> Path:
        return self.interim_dir / "source_manifest.json"


def load_m1a_config(path: Path | None = None, repo_root: Path | None = None) -> M1AConfig:
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "m1a.json")
    with cfg_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return M1AConfig(raw=raw, repo_root=root)
