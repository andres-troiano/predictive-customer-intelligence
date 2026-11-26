"""Tests for config loading and missing-data audit behavior."""

from __future__ import annotations

from customer_intelligence.m0.audit import inventory_files, run_m0_audit
from customer_intelligence.m0.config import find_repo_root, load_config


def test_load_config_and_required_files():
    cfg = load_config(repo_root=find_repo_root())
    assert "transactions.csv" in cfg.required_files
    assert "members_v3.csv" in cfg.required_files
    assert cfg.raw_dir.name == "kkbox"


def test_inventory_marks_missing_required_files():
    cfg = load_config(repo_root=find_repo_root())
    rows = inventory_files(cfg)
    required = [r for r in rows if r.required]
    assert required
    # In a clean checkout without downloaded data, required files are absent.
    assert all(not r.present for r in required)


def test_run_m0_audit_blocked_without_data():
    result = run_m0_audit(repo_root=find_repo_root())
    assert result["recommendation"] == "blocked"
    assert result["blocker"]["type"] == "dataset_access"
    assert "transactions.csv" in result["blocker"]["missing_required_files"]
