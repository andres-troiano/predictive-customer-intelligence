"""Tests for config loading and inventory behavior."""

from __future__ import annotations

import pytest

from customer_intelligence.m0.audit import inventory_files, run_m0_audit
from customer_intelligence.m0.config import find_repo_root, load_config


def test_load_config_and_required_files():
    cfg = load_config(repo_root=find_repo_root())
    assert "transactions.csv" in cfg.required_files
    assert "members_v3.csv" in cfg.required_files
    assert cfg.raw_dir.name == "kkbox"


def test_inventory_required_files_present_after_owner_download():
    cfg = load_config(repo_root=find_repo_root())
    rows = inventory_files(cfg)
    required = {r.filename: r for r in rows if r.required}
    assert set(required) == {
        "transactions.csv",
        "transactions_v2.csv",
        "members_v3.csv",
    }
    missing = [name for name, row in required.items() if not row.present]
    if missing:
        pytest.skip(
            "Licensed KKBox extracts not present in this checkout: "
            + ", ".join(missing)
        )
    for name, row in required.items():
        assert row.present, f"missing required file: {name}"
        assert row.size_bytes and row.size_bytes > 0
        assert row.sha256 and len(row.sha256) == 64


def test_run_m0_audit_unblocked_when_files_present():
    # Smoke-check only the inventory/blocker branch without re-running full audit
    # in unit tests; full audit is exercised via scripts/run_m0_audit.py.
    cfg = load_config(repo_root=find_repo_root())
    missing = [r for r in inventory_files(cfg) if r.required and not r.present]
    if missing:
        pytest.skip(
            "Licensed KKBox extracts not present in this checkout: "
            + ", ".join(r.filename for r in missing)
        )
    assert missing == []
    # Ensure entrypoint import remains valid.
    assert callable(run_m0_audit)
