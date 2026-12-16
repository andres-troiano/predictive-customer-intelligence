"""Shared M5.C registries and serialization helpers."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEY = ["msno", "landmark_days"]

# Frozen M5.B prediction files: evaluation label -> (file stem, population, horizon).
FROZEN_MODELS: dict[str, tuple[str, str, str]] = {
    "B0": ("B0", "F", "H180"),
    "D1": ("D1", "F", "H180"),
    "D2": ("D2", "F", "H180"),
    "D3": ("D3", "F", "H180"),
    "Hybrid-S2a": ("Hybrid_S2a", "F", "H180"),
    "Hybrid-S2b": ("Hybrid_S2b", "F", "H180"),
    "B0-R": ("B0_R", "R", "H180"),
    "D2-on-R": ("D2_on_R", "R", "H180"),
    "D2-R": ("D2R", "R", "H180"),
    "S2a-Full": ("S2a_Full", "R", "H180"),
    "S2a-Temporal": ("S2a_Temporal", "R", "H180"),
    "S2a-KM": ("S2a_KM", "R", "H180"),
    "S2b-Full": ("S2b_Full", "R", "H180"),
    "S2b-Temporal": ("S2b_Temporal", "R", "H180"),
    "S2b-KM": ("S2b_KM", "R", "H180"),
    "B0-S": ("B0_S", "S", "H180"),
    "D1-on-S": ("D1_on_S", "S", "H180"),
    "D2-on-S": ("D2_on_S", "S", "H180"),
    "D3-on-S": ("D3_on_S", "S", "H180"),
    "B0-150": ("B0_150", "S", "H150"),
    "D2-150": ("D2_150", "S", "H150"),
    "S1-Full": ("S1_Full", "S", "H150"),
    "S1-Temporal": ("S1_Temporal", "S", "H150"),
    "S1-KM": ("S1_KM", "S", "H150"),
}

SKILL_BASELINE = {"F_H180": "B0", "R_H180": "B0-R", "S_H180": "B0-S", "S_H150": "B0-150"}

# Evaluation tables (owner M5.C scope). Restricted variants reuse frozen predictions only.
TABLE_MODELS: dict[str, list[str]] = {
    "F_H180": ["B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b"],
    "R_H180": [
        "B0-R", "D1-on-R", "D2-on-R", "D3-on-R", "D2-R",
        "S2a-Full", "S2a-Temporal", "S2a-KM",
        "S2b-Full", "S2b-Temporal", "S2b-KM",
    ],
    "S_H180": [
        "B0-S", "D1-on-S", "D2-on-S", "D3-on-S", "D2-R-on-S",
        "S2a-Full-on-S", "S2a-Temporal-on-S", "S2a-KM-on-S",
        "S2b-Full-on-S", "S2b-Temporal-on-S", "S2b-KM-on-S",
    ],
    "S_H150": ["B0-150", "D2-150", "S1-Full", "S1-Temporal", "S1-KM"],
}

# Restricted (subset) prediction columns derived from frozen files by key join only.
RESTRICTED_FROM: dict[str, tuple[str, str]] = {
    "D1-on-R": ("D1", "R"),
    "D3-on-R": ("D3", "R"),
    "D2-R-on-S": ("D2-R", "S"),
    "S2a-Full-on-S": ("S2a-Full", "S"),
    "S2a-Temporal-on-S": ("S2a-Temporal", "S"),
    "S2a-KM-on-S": ("S2a-KM", "S"),
    "S2b-Full-on-S": ("S2b-Full", "S"),
    "S2b-Temporal-on-S": ("S2b-Temporal", "S"),
    "S2b-KM-on-S": ("S2b-KM", "S"),
}


def pred_path(interim_b: Path, landmark: int, stem: str) -> Path:
    return interim_b / f"pred_L{int(landmark)}_{stem}.parquet"


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [sanitize(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if obj is pd.NaT:
        return None
    return obj


def write_json(path: Path, payload: Any) -> str:
    """Write sanitized JSON; return SHA-256 of the written bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize(payload), indent=2, sort_keys=False)
    path.write_text(text + "\n", encoding="utf-8")
    return hashlib.sha256((text + "\n").encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_key_score(msno: str, salt: str) -> int:
    """Portable outcome-independent ordering score (SHA-256; never Python hash())."""
    return int(hashlib.sha256(f"{salt}|{msno}".encode("utf-8")).hexdigest()[:16], 16)


def stable_sample(df: pd.DataFrame, *, size: int, salt: str) -> pd.DataFrame:
    scores = np.array([stable_key_score(str(m), salt) for m in df["msno"].astype(str)], dtype=np.uint64)
    order = np.argsort(scores, kind="mergesort")[: min(size, len(df))]
    return df.iloc[order].sort_values("msno", kind="mergesort").reset_index(drop=True)


def one_to_one_merge(left: pd.DataFrame, right: pd.DataFrame, *, on: list[str], context: str) -> pd.DataFrame:
    """Inner join that fails loudly unless keys match exactly one-to-one on both sides."""
    if left.duplicated(on).any() or right.duplicated(on).any():
        raise RuntimeError(f"{context}: duplicate keys before join")
    lk = pd.MultiIndex.from_frame(left[on].astype({"msno": str}))
    rk = pd.MultiIndex.from_frame(right[on].astype({"msno": str}))
    if len(lk) != len(rk) or not lk.sort_values().equals(rk.sort_values()):
        missing_r = len(lk.difference(rk))
        missing_l = len(rk.difference(lk))
        raise RuntimeError(
            f"{context}: key sets differ (left-only {missing_r}, right-only {missing_l})"
        )
    out = left.merge(right, on=on, how="inner", validate="one_to_one")
    if len(out) != len(left):
        raise RuntimeError(f"{context}: join changed row count {len(left)} -> {len(out)}")
    return out
