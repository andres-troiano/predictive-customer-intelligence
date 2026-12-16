"""Aggregate figures for M3.B model comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "observed": "#222222",
    "km": "#1f4e79",
    "temporal": "#b85c38",
    "full": "#2f6b4f",
}


def fig_survival_curves(
    *,
    residual_max: int,
    observed: np.ndarray,
    km: np.ndarray,
    temporal: np.ndarray,
    full: np.ndarray,
    landmark: int,
    out: Path,
) -> None:
    days = np.arange(0, residual_max + 1)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.step(np.concatenate([[-1], days]), np.concatenate([[1.0], observed]), where="post", color=COLORS["observed"], label="Validation observed")
    ax.step(np.concatenate([[-1], days]), np.concatenate([[1.0], km]), where="post", color=COLORS["km"], label="KM baseline")
    ax.step(np.concatenate([[-1], days]), np.concatenate([[1.0], temporal]), where="post", color=COLORS["temporal"], label="Logistic Temporal")
    ax.step(np.concatenate([[-1], days]), np.concatenate([[1.0], full]), where="post", color=COLORS["full"], label="Logistic Full")
    ax.set_xlabel(f"Residual day after L{landmark}")
    ax.set_ylabel("S(d) = P(T > d)")
    ax.set_title(f"L{landmark}: mean predicted vs observed survival")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_daily_brier(
    *,
    residual_max: int,
    brier_km: np.ndarray,
    brier_temporal: np.ndarray,
    brier_full: np.ndarray,
    landmark: int,
    out: Path,
) -> None:
    days = np.arange(0, residual_max + 1)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.plot(days, brier_km, color=COLORS["km"], label="KM")
    ax.plot(days, brier_temporal, color=COLORS["temporal"], label="Logistic Temporal")
    ax.plot(days, brier_full, color=COLORS["full"], label="Logistic Full")
    ax.set_xlabel(f"Residual day after L{landmark}")
    ax.set_ylabel("Brier score BS(d)")
    ax.set_title(f"L{landmark}: daily Brier scores")
    ax.legend(frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_h150_distributions(
    *,
    temporal_terminal: np.ndarray,
    full_terminal: np.ndarray,
    landmark: int,
    out: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    bins = np.linspace(0, 1, 41)
    ax.hist(temporal_terminal, bins=bins, alpha=0.55, color=COLORS["temporal"], label="Logistic Temporal", density=True)
    ax.hist(full_terminal, bins=bins, alpha=0.55, color=COLORS["full"], label="Logistic Full", density=True)
    ax.set_xlabel(f"Predicted S(H150 residual) at L{landmark}")
    ax.set_ylabel("Density")
    ax.set_title(f"L{landmark}: individual H150 survival predictions")
    ax.legend(frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
