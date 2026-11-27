"""Compact scientific figures for M2 aggregates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from customer_intelligence.m2.km import KMCurve


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()


def figure_acquisition_volumes(volumes: list[dict[str, Any]], out: Path) -> None:
    df = pd.DataFrame(volumes)
    if df.empty:
        return
    df["acquisition_month"] = pd.to_datetime(df["acquisition_month"])
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for part, sub in df.groupby("temporal_partition"):
        ax.bar(
            sub["acquisition_month"].dt.strftime("%Y-%m"),
            sub["n_customers"],
            label=str(part),
            alpha=0.85,
        )
    ax.set_xlabel("Acquisition month")
    ax.set_ylabel("Customers")
    ax.set_title("Development acquisition volumes")
    ax.legend(frameon=False)
    ax.tick_params(axis="x", rotation=45)
    _savefig(out)


def figure_active_and_payments(
    active: list[dict[str, Any]],
    payments: list[dict[str, Any]],
    out: Path,
) -> None:
    a = pd.DataFrame(active)
    p = pd.DataFrame(payments)
    if a.empty or p.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    for part, sub in a.groupby("temporal_partition"):
        g = (
            sub.groupby("age_days", as_index=False)["active_share_among_complete_followup"]
            .mean()
        )
        axes[0].plot(g["age_days"], g["active_share_among_complete_followup"], marker="o", label=str(part))
    axes[0].set_xlabel("Customer age (days)")
    axes[0].set_ylabel("Active entitlement share")
    axes[0].set_title("Observable active entitlement")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(frameon=False)

    for part, sub in p.groupby("temporal_partition"):
        g = (
            sub.groupby("age_days", as_index=False)[
                "mean_cum_pay_per_original_complete_ntd"
            ].mean()
        )
        axes[1].plot(
            g["age_days"],
            g["mean_cum_pay_per_original_complete_ntd"],
            marker="o",
            label=str(part),
        )
    axes[1].set_xlabel("Customer age (days)")
    axes[1].set_ylabel("Mean cumulative payments (NTD)")
    axes[1].set_title("Cumulative payments / original member")
    axes[1].legend(frameon=False)
    _savefig(out)


def _plot_km(ax, curve: KMCurve, label: str, color: str | None = None) -> None:
    if curve.times.size == 0:
        return
    t = list(curve.times)
    s = list(curve.survival)
    # step plot from survival=1 at t before first event if first event > 0
    t_plot = [0.0] + t
    s_plot = [1.0] + s
    ax.step(t_plot, s_plot, where="post", label=label, color=color)
    ax.fill_between(
        t,
        curve.survival_ci_low,
        curve.survival_ci_high,
        step="post",
        alpha=0.15,
        color=color,
    )


def figure_km_curves(curves: dict[str, KMCurve], out_dir: Path) -> list[str]:
    written: list[str] = []

    # Acquisition-anchored by partition
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for key, label, color in [
        ("acquisition_initial_train", "initial_train", "#1f4e79"),
        ("acquisition_validation", "validation", "#b85c38"),
        ("acquisition_development_pooled", "pooled", "#4a4a4a"),
    ]:
        if key in curves:
            _plot_km(ax, curves[key], label, color=color)
    ax.set_xlabel("Days since acquisition (calendar)")
    ax.set_ylabel("First-churn survival S(t)")
    ax.set_title("Acquisition-anchored Kaplan–Meier (H150)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    path = out_dir / "km_acquisition_anchored.png"
    _savefig(path)
    written.append(str(path.name))

    # Landmark conditional pooled
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, L in zip(axes, (30, 60)):
        key = f"L{L}_development_pooled"
        if key in curves:
            _plot_km(ax, curves[key], f"L{L} pooled", color="#1f4e79")
        ax.set_xlabel("Residual calendar days after landmark")
        ax.set_title(f"Landmark-conditional KM (L{L})")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("First-churn survival S(u)")
    path = out_dir / "km_landmark_conditional.png"
    _savefig(path)
    written.append(str(path.name))
    return written


def figure_empirical_hazard(hazard_rows: list[dict[str, Any]], out: Path, title: str) -> None:
    df = pd.DataFrame(hazard_rows)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    mid = (df["interval_left"] + df["interval_right"]) / 2.0
    ax.bar(mid, df["empirical_hazard"], width=(df["interval_right"] - df["interval_left"]) * 0.9)
    ax.set_xlabel("Time interval (days)")
    ax.set_ylabel("Empirical hazard")
    ax.set_title(title)
    _savefig(out)
