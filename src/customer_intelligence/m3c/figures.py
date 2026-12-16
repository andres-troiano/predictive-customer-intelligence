"""Publication-quality aggregate figures for M3.C."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "km": "#4C566A",
    "temporal": "#5E81AC",
    "full": "#BF616A",
    "observed": "#2E3440",
}


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#3B4252",
            "axes.labelcolor": "#2E3440",
            "xtick.color": "#2E3440",
            "ytick.color": "#2E3440",
            "text.color": "#2E3440",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def fig_reliability_h150(
    *,
    landmark: int,
    temporal_rows: list[dict[str, Any]],
    full_rows: list[dict[str, Any]],
    km_point: dict[str, float],
    out: Path,
) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, rows, title, color in [
        (axes[0], temporal_rows, "Logistic Temporal", COLORS["temporal"]),
        (axes[1], full_rows, "Logistic Full", COLORS["full"]),
    ]:
        x = [r["mean_predicted_survival"] for r in rows]
        y = [r["observed_survival"] for r in rows]
        yerr_lo = [r["observed_survival"] - r["wilson_low"] for r in rows]
        yerr_hi = [r["wilson_high"] - r["observed_survival"] for r in rows]
        ax.errorbar(x, y, yerr=[yerr_lo, yerr_hi], fmt="o", color=color, label=title)
        ax.plot([0, 1], [0, 1], "--", color="#888888", label="Identity")
        ax.scatter(
            [km_point["mean_predicted_survival"]],
            [km_point["observed_survival"]],
            marker="s",
            s=60,
            color=COLORS["km"],
            label="KM",
            zorder=5,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted survival")
        ax.set_ylabel("Observed survival")
        ax.set_title(f"L{landmark} H150 — {title}")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_capture_curves(
    *,
    landmark: int,
    temporal_curve: dict[str, list[float]],
    full_curve: dict[str, list[float]],
    out: Path,
) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(
        temporal_curve["population_fraction"],
        temporal_curve["capture"],
        color=COLORS["temporal"],
        label="Temporal",
    )
    ax.plot(
        full_curve["population_fraction"],
        full_curve["capture"],
        color=COLORS["full"],
        label="Full",
    )
    ax.plot([0, 1], [0, 1], "--", color=COLORS["km"], label="Random")
    ax.set_xlabel("Population fraction targeted (highest risk)")
    ax.set_ylabel("Fraction of churn events captured")
    ax.set_title(f"L{landmark} H150 cumulative gains")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_calibration_gap_over_time(
    *,
    landmark: int,
    residual_max: int,
    gaps_pp: dict[str, list[float]],
    out: Path,
) -> None:
    _style()
    days = np.arange(0, residual_max + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, label in [("km", "KM"), ("temporal", "Temporal"), ("full", "Full")]:
        ax.plot(days, gaps_pp[key], color=COLORS[key], label=label)
    ax.axhline(0.0, color="#888888", linestyle="--", linewidth=1)
    ax.set_xlabel("Residual day")
    ax.set_ylabel("Signed survival gap (pp)")
    ax.set_title(f"L{landmark} calibration gap over residual time")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_daily_event_mass(
    *,
    landmark: int,
    residual_max: int,
    observed: list[float],
    expected: dict[str, list[float]],
    out: Path,
) -> None:
    _style()
    days = np.arange(0, residual_max + 1)
    # Aggregate to 5-day bins if dense
    bin_w = 5 if residual_max > 60 else 1
    if bin_w > 1:
        edges = np.arange(0, residual_max + bin_w, bin_w)
        centers = edges[:-1] + bin_w / 2.0

        def agg(arr):
            a = np.asarray(arr, dtype=float)
            return np.add.reduceat(a, edges[:-1][edges[:-1] <= residual_max])

        # Fix reduceat length
        n_bins = int(np.ceil((residual_max + 1) / bin_w))
        obs_b = np.zeros(n_bins)
        exp_b = {k: np.zeros(n_bins) for k in expected}
        for d in range(residual_max + 1):
            b = d // bin_w
            obs_b[b] += observed[d]
            for k in expected:
                exp_b[k][b] += expected[k][d]
        x = (np.arange(n_bins) + 0.5) * bin_w
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, obs_b, color=COLORS["observed"], label="Observed", linewidth=1.5)
        for k, lab in [("temporal", "Temporal"), ("full", "Full")]:
            ax.plot(x, exp_b[k], color=COLORS[k], label=lab, alpha=0.9)
        ax.set_xlabel(f"Residual day ({bin_w}-day aggregates)")
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(days, observed, color=COLORS["observed"], label="Observed")
        for k, lab in [("temporal", "Temporal"), ("full", "Full")]:
            ax.plot(days, expected[k], color=COLORS[k], label=lab)
        ax.set_xlabel("Residual day")
    ax.set_ylabel("Event count")
    ax.set_title(f"L{landmark} observed vs expected daily churn event mass")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_structured_survival(
    *,
    landmark: int,
    residual_max: int,
    observed: np.ndarray,
    predicted: dict[str, np.ndarray],
    out: Path,
) -> None:
    _style()
    days = np.arange(0, residual_max + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(days, observed, color=COLORS["observed"], label="Observed", linewidth=2)
    for key, lab in [("km", "KM"), ("temporal", "Temporal"), ("full", "Full")]:
        ax.plot(days, predicted[key], color=COLORS[key], label=lab)
    ax.set_xlabel("Residual day")
    ax.set_ylabel("Survival")
    ax.set_title(f"L{landmark} structured-comparator survival")
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_bootstrap_improvements(
    *,
    landmark: int,
    pairs: dict[str, Any],
    out: Path,
) -> None:
    _style()
    labels = []
    points = []
    lo = []
    hi = []
    order = ["temporal_over_km", "full_over_km", "full_over_temporal"]
    pretty = {
        "temporal_over_km": "Temporal − KM",
        "full_over_km": "Full − KM",
        "full_over_temporal": "Full − Temporal",
    }
    for key in order:
        if key not in pairs:
            continue
        p = pairs[key]
        labels.append(pretty[key])
        points.append(p["improvement_point"])
        lo.append(p["ci95_low"])
        hi.append(p["ci95_high"])
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.errorbar(
        points,
        y,
        xerr=[np.asarray(points) - np.asarray(lo), np.asarray(hi) - np.asarray(points)],
        fmt="o",
        color=COLORS["full"],
        capsize=4,
    )
    ax.axvline(0.0, color="#888888", linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("MeanDailyBrier improvement (positive = better)")
    ax.set_title(f"L{landmark} paired bootstrap 95% CIs")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
