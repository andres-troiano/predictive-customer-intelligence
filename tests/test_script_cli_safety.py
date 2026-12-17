"""Regression tests: entry-point CLIs must not run science on --help / bad args."""

from __future__ import annotations

import importlib.util
import io
import os
import subprocess
import sys
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from customer_intelligence.m0.config import find_repo_root
from customer_intelligence.script_cli import make_parser, parse_no_args


ROOT = find_repo_root(Path(__file__).resolve())
SCRIPTS = ROOT / "scripts"

# No-argument scientific entry points (must reject unknowns; help exits before runners).
NO_ARG_SCRIPTS: dict[str, tuple[str, str]] = {
    "run_m0_audit.py": ("customer_intelligence.m0.audit", "run_m0_audit"),
    "run_m0_targeted_review.py": ("customer_intelligence.m0.targeted_review", "run_targeted_review"),
    "run_m1b.py": ("customer_intelligence.lifecycle.pipeline", "run_m1b"),
    "run_m1c.py": ("customer_intelligence.landmarks.pipeline", "run_m1c"),
    "run_m2.py": ("customer_intelligence.m2.pipeline", "run_m2"),
    "run_m3a.py": ("customer_intelligence.m3a.pipeline", "run_m3a"),
    "run_m3b.py": ("customer_intelligence.m3b.pipeline", "run_m3b"),
    "run_m3c.py": ("customer_intelligence.m3c.pipeline", "run_m3c"),
    "run_m3_numerical_review.py": (
        "customer_intelligence.m3_numerical_review.pipeline",
        "run_numerical_review",
    ),
    "run_m4a.py": ("customer_intelligence.m4a.pipeline", "run_m4a"),
    "run_m4_c1.py": ("customer_intelligence.m4.pipeline", "run_m4_c1"),
    "run_m4_c2.py": ("customer_intelligence.m4.pipeline_c2", "run_m4_c2"),
    "run_m4_d1.py": ("customer_intelligence.m4.pipeline_d1", "run_m4_d1"),
    "run_m4_d2.py": ("customer_intelligence.m4.pipeline_d2", "run_m4_d2"),
    "run_m4_e.py": ("customer_intelligence.m4.pipeline_e", "run_m4_e"),
    "run_m4_e_targeted_review.py": (
        "customer_intelligence.m4.pipeline_e_review",
        "run_m4_e_targeted_review",
    ),
    "run_m4_f_repro_audit.py": ("customer_intelligence.m4a.pipeline", "run_m4a"),
    "run_m5_a.py": ("customer_intelligence.m5.pipeline", "run_m5_a"),
    "run_m5_b.py": ("customer_intelligence.m5.pipeline_b", "run_m5_b"),
}

ARG_SCRIPTS = ("run_m1a.py", "run_m3_corrected.py", "run_m5_c.py", "run_m5_d1.py")

CONFIG_PATCH_TARGETS = (
    "customer_intelligence.lifecycle.config.load_m1b_config",
    "customer_intelligence.landmarks.config.load_m1c_config",
    "customer_intelligence.m2.config.load_m2_config",
    "customer_intelligence.m3a.config.load_m3a_config",
    "customer_intelligence.m3b.config.load_m3b_config",
    "customer_intelligence.m3c.config.load_m3c_config",
    "customer_intelligence.m4a.config.load_m4a_config",
    "customer_intelligence.m4.config.load_m4_c1_config",
    "customer_intelligence.m4.config_c2.load_m4_c2_config",
    "customer_intelligence.m4.config_d1.load_m4_d1_config",
    "customer_intelligence.m4.config_d2.load_m4_d2_config",
    "customer_intelligence.m4.config_e.load_m4_e_config",
    "customer_intelligence.m5.config.load_m5_a_config",
    "customer_intelligence.m5.config_b.load_m5_b_config",
)


def _load_script(name: str) -> ModuleType:
    path = SCRIPTS / name
    spec = importlib.util.spec_from_file_location(f"cli_safety_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _help_text(main_fn, argv: list[str]) -> str:
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        with pytest.raises(SystemExit) as ei:
            main_fn(argv)
    assert ei.value.code == 0
    return buf_out.getvalue() + buf_err.getvalue()


def _fake_pipeline_result() -> dict:
    return {
        "ok": True,
        "status": "complete",
        "wall_seconds": 0,
        "recommendation": "ok",
        "blocker": None,
        "packages": {},
        "temporal_passed": True,
        "invalid_prior_rejected": True,
        "milestone": "test",
        "resource_use": {"elapsed_seconds": 0},
        "structural_entitlement": {"decision": "ok"},
        "results_by_landmark": {},
        "key_findings_preview": {},
        "elapsed_seconds": 0,
        "reconstruction": {
            "n_population_c_customers": 0,
            "n_episodes": 0,
            "acquisition_anchor": {},
            "same_day_sensitivity": {},
            "fixed_horizon_diagnostics": {},
        },
        "reconciliation": {"population_c": {}, "monetary_reconciliation": {}},
    }


def test_parse_no_args_helper_rejects_unknown() -> None:
    with pytest.raises(SystemExit) as ei:
        parse_no_args(description="demo", argv=["--not-real"])
    assert ei.value.code == 2


def test_make_parser_disables_abbrev() -> None:
    p = make_parser(description="demo")
    p.add_argument("--stage", required=True)
    with pytest.raises(SystemExit):
        p.parse_args(["--sta", "preflight"])


@pytest.mark.parametrize("script", sorted(NO_ARG_SCRIPTS))
def test_no_arg_script_help_does_not_call_runner(script: str) -> None:
    mod = _load_script(script)
    module_path, attr = NO_ARG_SCRIPTS[script]
    with patch(f"{module_path}.{attr}") as runner:
        text = _help_text(mod.main, ["--help"])
        assert "usage" in text.lower()
        runner.assert_not_called()
        _help_text(mod.main, ["-h"])
        runner.assert_not_called()


@pytest.mark.parametrize("script", sorted(NO_ARG_SCRIPTS))
def test_no_arg_script_rejects_unknown(script: str) -> None:
    mod = _load_script(script)
    module_path, attr = NO_ARG_SCRIPTS[script]
    with patch(f"{module_path}.{attr}") as runner:
        with pytest.raises(SystemExit) as ei:
            mod.main(["--definitely-not-supported"])
        assert ei.value.code == 2
        runner.assert_not_called()


@pytest.mark.parametrize(
    "script",
    [
        "run_m4a.py",
        "run_m4_c1.py",
        "run_m5_a.py",
        "run_m5_b.py",
        "run_m2.py",
    ],
)
def test_selected_no_arg_scripts_dispatch_when_mocked(script: str) -> None:
    mod = _load_script(script)
    module_path, attr = NO_ARG_SCRIPTS[script]
    cfg = MagicMock()
    cfg.artifacts_dir = ROOT / "artifacts" / "_cli_safety_test_unused"
    with ExitStack() as stack:
        runner = stack.enter_context(
            patch(f"{module_path}.{attr}", return_value=_fake_pipeline_result())
        )
        stack.enter_context(
            patch("customer_intelligence.m0.config.find_repo_root", return_value=ROOT)
        )
        for conf_target in CONFIG_PATCH_TARGETS:
            stack.enter_context(patch(conf_target, return_value=cfg))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = mod.main([])
        assert code == 0
        assert runner.called


@pytest.mark.parametrize("script", ARG_SCRIPTS)
def test_arg_script_help_exits_zero(script: str) -> None:
    mod = _load_script(script)
    text = _help_text(mod.main, ["--help"])
    assert "usage" in text.lower()


def test_run_m5_c_requires_stage_without_running() -> None:
    mod = _load_script("run_m5_c.py")
    with patch("customer_intelligence.m5.pipeline_c.run_preflight_stage") as pre:
        with pytest.raises(SystemExit) as ei:
            mod.main([])
        assert ei.value.code == 2
        pre.assert_not_called()


def test_run_m5_d1_requires_stage_without_running() -> None:
    mod = _load_script("run_m5_d1.py")
    with patch("customer_intelligence.m5.pipeline_d1.run_m5_d1") as run:
        with pytest.raises(SystemExit) as ei:
            mod.main([])
        assert ei.value.code == 2
        run.assert_not_called()


def test_run_m1a_help_and_unknown() -> None:
    mod = _load_script("run_m1a.py")
    with patch("customer_intelligence.data.pipeline.run_m1a") as run:
        _help_text(mod.main, ["--help"])
        run.assert_not_called()
        with pytest.raises(SystemExit) as ei:
            mod.main(["--nope"])
        assert ei.value.code == 2
        run.assert_not_called()


def test_run_m1a_skip_ingest_dispatches_mocked() -> None:
    mod = _load_script("run_m1a.py")
    cfg = MagicMock()
    cfg.artifacts_dir = ROOT / "artifacts" / "m1a"
    with patch(
        "customer_intelligence.data.pipeline.run_m1a",
        return_value={
            "wall_seconds": 0,
            "reconciliation": {"population_c": {}, "monetary_reconciliation": {}},
        },
    ) as run, patch(
        "customer_intelligence.data.config.load_m1a_config", return_value=cfg
    ), patch(
        "customer_intelligence.m0.config.find_repo_root", return_value=ROOT
    ):
        with redirect_stdout(io.StringIO()):
            assert mod.main(["--skip-ingest"]) == 0
        run.assert_called_once()
        assert run.call_args.kwargs.get("skip_ingest") is True


@pytest.mark.parametrize(
    "script",
    [
        "run_m4a.py",
        "run_m4_c1.py",
        "run_m5_a.py",
        "run_m5_b.py",
        "run_m5_c.py",
    ],
)
def test_subprocess_help_smoke_bounded(script: str) -> None:
    """Controlled smoke: real process, short timeout, help only."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        env=env,
    )
    assert proc.returncode == 0
    assert "usage" in (proc.stdout + proc.stderr).lower()
