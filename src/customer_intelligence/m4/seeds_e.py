"""Portable bootstrap seed resolution for M4.E / M5.

Official M4.E comparison seeds are frozen in ``configs/m4_bootstrap_seeds.json``.
New comparison identifiers without a frozen seed use SHA-256 derivation — never
Python's process-salted ``hash()``.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any


def _default_seeds_path() -> Path:
    # src/customer_intelligence/m4/seeds_e.py → repo root
    return Path(__file__).resolve().parents[3] / "configs" / "m4_bootstrap_seeds.json"


@lru_cache(maxsize=4)
def load_bootstrap_seed_manifest(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else _default_seeds_path()
    raw = json.loads(p.read_text())
    return raw


def frozen_comparison_seeds(path: str | Path | None = None) -> dict[str, int]:
    """Return label → integer seed for all frozen M4 bootstrap comparisons."""
    man = load_bootstrap_seed_manifest(path)
    out: dict[str, int] = {}
    for family in ("primary", "secondary", "exploratory", "supplementary"):
        block = man.get("comparisons", {}).get(family, {})
        for label, seed in block.items():
            out[str(label)] = int(seed)
    # Flat aliases
    for label, seed in man.get("seeds_by_label", {}).items():
        out[str(label)] = int(seed)
    return out


def stable_seed_from_identifier(
    identifier: str,
    *,
    base_seed: int,
    offset: int = 0,
    modulus: int = 1000,
) -> int:
    """Deterministic seed from an explicit comparison identifier (SHA-256)."""
    digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()
    return int(base_seed) + int(offset) + (int(digest[:8], 16) % int(modulus))


def comparison_identifier(
    *,
    family: str,
    landmark_days: int | None,
    model_a: str,
    model_b: str,
    population: str,
    horizon: int | None = 180,
    role: str = "bootstrap",
) -> str:
    """Unambiguous portable comparison id (not a display label)."""
    L = "NA" if landmark_days is None else str(int(landmark_days))
    H = "NA" if horizon is None else str(int(horizon))
    return "|".join(
        [
            "m4",
            role,
            family,
            f"L{L}",
            f"H{H}",
            population,
            model_a,
            model_b,
        ]
    )


def resolve_bootstrap_seed(
    label: str,
    *,
    identifier: str | None = None,
    base_seed: int | None = None,
    offset: int = 0,
    manifest_path: str | Path | None = None,
) -> int:
    """Resolve seed: frozen official label first, else SHA-256 of identifier."""
    frozen = frozen_comparison_seeds(manifest_path)
    if label in frozen:
        return frozen[label]
    if identifier is None:
        raise KeyError(
            f"No frozen seed for label {label!r} and no identifier for stable derivation"
        )
    man = load_bootstrap_seed_manifest(manifest_path)
    base = int(base_seed if base_seed is not None else man["bootstrap_seed"])
    return stable_seed_from_identifier(identifier, base_seed=base, offset=offset)


def m5_primary_seed(label: str, *, manifest_path: str | Path | None = None) -> int:
    """M5 uses distinct recorded seeds; fall back to SHA of m5|label."""
    man = load_bootstrap_seed_manifest(manifest_path)
    m5 = man.get("m5", {})
    if label in m5.get("seeds_by_label", {}):
        return int(m5["seeds_by_label"][label])
    base = int(m5.get("bootstrap_seed", man["bootstrap_seed"] + 1_000_000))
    return stable_seed_from_identifier(
        f"m5|primary|{label}",
        base_seed=base,
        offset=0,
        modulus=1_000_000,
    )
