"""Protocol verification against the M4 freeze and selected artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from customer_intelligence.m4.freeze import validate_freeze_against_artifacts
from customer_intelligence.m4.survival_join import EXPECTED_C
from customer_intelligence.m5.config import M5AConfig, load_json


REQUIRED_INVENTORY_KEYS = [
    "F_H180",
    "R_H180",
    "S_baseline_H180",
    "S_H150",
    "derived_operational",
    "predeclared_sensitivities",
]

REQUIRED_RESOLVED_FAMILIES = ["D1", "D2", "D3", "D2_R", "D2_150", "S2a", "S2b"]

GB_KEYS = [
    "config_id",
    "max_iter",
    "max_leaf_nodes",
    "min_samples_leaf",
    "l2_regularization",
    "learning_rate",
    "max_bins",
    "early_stopping",
    "random_state",
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_gb_complete(cfg: dict[str, Any], *, label: str) -> list[str]:
    issues: list[str] = []
    for k in GB_KEYS:
        if k not in cfg:
            issues.append(f"{label}: missing key {k}")
        elif cfg[k] is None:
            issues.append(f"{label}: null key {k}")
    # Zero is a valid regularization / early_stopping=False must stay False
    if "l2_regularization" in cfg and cfg["l2_regularization"] is None:
        issues.append(f"{label}: l2_regularization must not be null (0.0 is valid)")
    if cfg.get("early_stopping") is True:
        issues.append(f"{label}: early_stopping must remain False")
    return issues


def verify_protocol(cfg: M5AConfig) -> dict[str, Any]:
    """Verify freeze completeness and resolved configs. Stop on scientific ambiguity."""
    issues: list[str] = []
    ambiguities: list[str] = []

    freeze_path = cfg.path("m4_freeze")
    if not freeze_path.exists():
        ambiguities.append(f"Missing freeze manifest: {freeze_path}")
        return {
            "ok": False,
            "ambiguities": ambiguities,
            "issues": issues,
            "stop_before_fit": True,
        }

    freeze = load_json(freeze_path)
    freeze_sha = file_sha256(freeze_path)

    inv = freeze.get("model_inventory_m5") or {}
    for key in REQUIRED_INVENTORY_KEYS:
        if key not in inv:
            ambiguities.append(f"Freeze model_inventory_m5 missing {key}")

    # Ridge lambda freeze
    ridge = freeze.get("ridge_lambda_freeze") or {}
    for L in ("30", "60"):
        if L not in ridge or ridge[L].get("selected_lambda") is None:
            ambiguities.append(f"Missing ridge selected_lambda for L{L}")
        else:
            resolved = cfg.selected("D1", int(L))
            if float(resolved["lambda"]) != float(ridge[L]["selected_lambda"]):
                issues.append(
                    f"D1 L{L} lambda mismatch freeze={ridge[L]['selected_lambda']} "
                    f"resolved={resolved['lambda']}"
                )

    # M3 C
    for L in (30, 60):
        for spec in ("temporal", "full"):
            expected = EXPECTED_C[(L, spec)]
            got = float(cfg.raw["m3_selected_C"][str(L)][spec])
            if got != float(expected):
                issues.append(f"M3 C mismatch L{L} {spec}: expected {expected} got {got}")
            primary = load_json(cfg.path("m3_corrected_primary_results"))
            rows = primary[str(L)]
            name = "logistic_temporal" if spec == "temporal" else "logistic_full"
            match = [r for r in rows if r.get("model") == name]
            if not match or float(match[0]["selected_C"]) != float(expected):
                issues.append(f"M3 primary_results C mismatch for L{L} {spec}")

    # Cross-check resolved against authoritative selected artifacts
    selected_c1 = load_json(cfg.path("selected_c1"))
    selected_d3 = load_json(cfg.path("selected_d3"))
    selected_d2 = load_json(cfg.path("selected_d2"))
    selected_d2150 = load_json(cfg.path("selected_d2150"))

    for L in (30, 60):
        Ls = str(L)
        # D1 / D2 from C1
        for fam, key in (("D1", "D1"), ("D2", "D2")):
            art = selected_c1[Ls][key]
            res = cfg.selected(fam, L)
            if fam == "D1":
                if float(art["lambda"]) != float(res["lambda"]):
                    issues.append(f"{fam} L{L} lambda artifact mismatch")
            else:
                for hk in ("max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization"):
                    if art[hk] != res[hk]:
                        issues.append(f"{fam} L{L} {hk}: artifact={art[hk]} resolved={res[hk]}")
                issues.extend(_assert_gb_complete(res, label=f"{fam}_L{L}"))

        # D3
        d3 = selected_d3[Ls]["selected"]
        res = cfg.selected("D3", L)
        for hk in ("max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization"):
            if d3[hk] != res[hk]:
                issues.append(f"D3 L{L} {hk} mismatch")
        issues.extend(_assert_gb_complete(res, label=f"D3_L{L}"))

        # D2-R / S2a / S2b
        for fam, art_key in (("D2_R", f"D2R_L{L}"), ("S2a", f"S2a_L{L}"), ("S2b", f"S2b_L{L}")):
            art = selected_d2[art_key]
            res = cfg.selected(fam, L)
            for hk in ("max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization"):
                if art[hk] != res[hk]:
                    issues.append(f"{fam} L{L} {hk} mismatch vs {art_key}")
            issues.extend(_assert_gb_complete(res, label=f"{fam}_L{L}"))

        # D2-150
        art = selected_d2150[Ls]
        res = cfg.selected("D2_150", L)
        for hk in ("max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization"):
            if art[hk] != res[hk]:
                issues.append(f"D2_150 L{L} {hk} mismatch")
        issues.extend(_assert_gb_complete(res, label=f"D2_150_L{L}"))

    for fam in REQUIRED_RESOLVED_FAMILIES:
        if fam not in cfg.resolved_selected:
            ambiguities.append(f"resolved_selected missing family {fam}")

    # Feature / preprocessing contracts present in freeze
    if not freeze.get("feature_policy"):
        ambiguities.append("Freeze missing feature_policy")
    if not freeze.get("refit_order_m5"):
        ambiguities.append("Freeze missing refit_order_m5")
    if freeze.get("cutoffs", {}).get("final_refit") != cfg.final_refit_cutoff:
        issues.append("Final refit cutoff mismatch vs freeze")

    freeze_checks = validate_freeze_against_artifacts(cfg.repo_root, freeze)

    # Scope hard rules
    scope = cfg.raw.get("scope", {})
    if scope.get("held_out_inspection") or scope.get("held_out_prediction_generation"):
        ambiguities.append("M5.A config incorrectly authorizes held-out access")

    ok = not ambiguities and not issues
    return {
        "ok": ok,
        "stop_before_fit": bool(ambiguities),
        "ambiguities": ambiguities,
        "issues": issues,
        "freeze_path": str(freeze_path.relative_to(cfg.repo_root)),
        "freeze_sha256": freeze_sha,
        "freeze_validation_checks": freeze_checks,
        "inventory": inv,
        "m3_selected_C": cfg.raw["m3_selected_C"],
        "ridge_lambda_freeze": ridge,
        "projection": freeze.get("monetary_target", {}).get("projection"),
        "survival_primary_source": inv.get("survival_primary_source"),
        "note": (
            "No remaining scientific decision required for M5.A refit; "
            "hyperparameters resolved from authoritative M4 selected artifacts."
            if ok
            else "Resolve ambiguities/issues before fitting."
        ),
    }
