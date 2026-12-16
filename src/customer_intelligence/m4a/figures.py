"""Diagnostic figures for M4.A (private artifacts only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def figure_target_distribution(con: duckdb.DuckDBPyConnection, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=False)
    panels = [
        ("initial_train", 30, axes[0, 0]),
        ("validation", 30, axes[0, 1]),
        ("initial_train", 60, axes[1, 0]),
        ("validation", 60, axes[1, 1]),
    ]
    for partition, landmark, ax in panels:
        y = con.execute(
            f"""
            SELECT remaining_payments_ntd AS y
            FROM analysis.dev_landmarks
            WHERE temporal_partition = '{partition}' AND landmark_days = {landmark}
            """
        ).df()["y"].to_numpy(dtype=float)
        n = len(y)
        frac0 = float(np.mean(y == 0)) if n else 0.0
        pos = y[y > 0]
        # Cap display at 99th percentile of positive to avoid rare extremes dominating
        if len(pos):
            cap = float(np.percentile(pos, 99))
            ax.hist(pos[pos <= cap], bins=40, color="#2c5f7c", alpha=0.85)
            ax.set_xlabel(f"Y | Y>0 (plot capped at p99={cap:.0f} NTD)")
        ax.set_title(f"{partition} L{landmark}\nzero mass={frac0:.1%} (n={n:,})")
        ax.set_ylabel("customers")
    fig.suptitle("Remaining payments: zero mass (title) + positive histogram")
    _savefig(out)


def figure_payment_counts(con: duckdb.DuckDBPyConnection, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, landmark in zip(axes, [30, 60]):
        for partition, color in (("initial_train", "#2c5f7c"), ("validation", "#b35c1e")):
            n_rem = con.execute(
                f"""
                SELECT f.n_remaining
                FROM analysis.remaining_payment_facts f
                WHERE f.temporal_partition = '{partition}' AND f.landmark_days = {landmark}
                """
            ).df()["n_remaining"].to_numpy(dtype=int)
            # collapse >6
            capped = np.clip(n_rem, 0, 7)
            counts = np.bincount(capped, minlength=8)
            shares = counts / counts.sum() if counts.sum() else counts
            labels = [str(i) for i in range(7)] + [">6"]
            x = np.arange(len(labels))
            offset = -0.2 if partition == "initial_train" else 0.2
            ax.bar(x + offset, shares, width=0.4, label=partition, color=color)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
        ax.set_title(f"L{landmark}")
        ax.set_xlabel("N_remaining (events)")
        ax.set_ylabel("share of customers")
        ax.legend()
    fig.suptitle("Remaining eligible payment event counts (full monetary)")
    _savefig(out)


def figure_value_by_lifecycle(con: duckdb.DuckDBPyConnection, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, landmark in zip(axes, [30, 60]):
        df = con.execute(
            f"""
            SELECT temporal_partition, landmark_lifecycle_state AS state,
                   AVG(remaining_payments_ntd) AS mean_y,
                   COUNT(*) AS n
            FROM analysis.dev_landmarks
            WHERE landmark_days = {landmark}
            GROUP BY 1, 2
            ORDER BY 1, 2
            """
        ).df()
        states = sorted(df["state"].unique())
        x = np.arange(len(states))
        width = 0.35
        for i, (partition, color) in enumerate(
            (("initial_train", "#2c5f7c"), ("validation", "#b35c1e"))
        ):
            sub = df[df["temporal_partition"] == partition].set_index("state")
            means = [float(sub.loc[s, "mean_y"]) if s in sub.index else 0.0 for s in states]
            ax.bar(x + (i - 0.5) * width, means, width=width, label=partition, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(states, rotation=30, ha="right")
        ax.set_title(f"L{landmark}")
        ax.set_ylabel("mean remaining NTD")
        ax.legend()
    fig.suptitle("Mean remaining payments by landmark lifecycle state")
    _savefig(out)


def figure_tail_contribution(horizon: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = []
    shares = []
    colors = []
    for cell in horizon["cells"]:
        if cell["population"] != "full_monetary":
            continue
        labels.append(f"{cell['temporal_partition'][:5]} L{cell['landmark_days']}")
        shares.append(100 * (cell["share_remaining_value_in_tail"] or 0))
        colors.append("#2c5f7c" if cell["temporal_partition"] == "initial_train" else "#b35c1e")
    ax.bar(labels, shares, color=colors)
    ax.set_ylabel("% of remaining value in (A+150, A+180]")
    ax.set_title("Monetary contribution of H150–H180 payment-date tail")
    for i, v in enumerate(shares):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)
    _savefig(out)


def figure_renewal_offsets(schedule: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, landmark in zip(axes, [30, 60]):
        for partition, color in (("initial_train", "#2c5f7c"), ("validation", "#b35c1e")):
            row = next(
                (
                    r
                    for r in schedule["first_future_payment_vs_e0"]
                    if r["temporal_partition"] == partition and r["landmark_days"] == landmark
                ),
                None,
            )
            if not row:
                continue
            shares = row["first_future_vs_e0_class_shares"]
            cats = ["before", "exact", "after", "no_future_payment"]
            vals = [100 * (shares.get(c) or 0) for c in cats]
            x = np.arange(len(cats))
            offset = -0.2 if partition == "initial_train" else 0.2
            ax.bar(x + offset, vals, width=0.4, label=partition, color=color)
            ax.set_xticks(x)
            ax.set_xticklabels(cats, rotation=20, ha="right")
        ax.set_title(f"Structured L{landmark}: first future pay vs E0")
        ax.set_ylabel("% of structured customers")
        ax.legend()
    fig.suptitle("First future payment timing relative to observable expiration E0")
    _savefig(out)


def figure_amount_stability(stability: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = []
    last_m = []
    list_m = []
    for cell in stability["cells"]:
        labels.append(f"{cell['temporal_partition'][:5]} L{cell['landmark_days']}")
        last = cell["by_observable_quantity"]["last_eligible_payment_amount_ntd"][
            "first_future_payment"
        ]["frac_exact_match"]
        lst = cell["by_observable_quantity"]["observable_plan_list_price"][
            "first_future_payment"
        ]["frac_exact_match"]
        last_m.append(100 * (last or 0))
        list_m.append(100 * (lst or 0))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, last_m, width=0.4, label="match last payment", color="#2c5f7c")
    ax.bar(x + 0.2, list_m, width=0.4, label="match list price", color="#b35c1e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("% exact match (first future payment)")
    ax.set_title("Structured: first future amount vs landmark observables")
    ax.legend()
    _savefig(out)


def write_figures(
    con: duckdb.DuckDBPyConnection,
    cfg_figures_dir: Path,
    *,
    horizon: dict[str, Any],
    schedule: dict[str, Any],
    stability: dict[str, Any],
) -> list[str]:
    names = [
        "target_distribution.png",
        "payment_counts.png",
        "value_by_lifecycle.png",
        "tail_contribution.png",
        "renewal_offsets.png",
        "amount_stability.png",
    ]
    figure_target_distribution(con, cfg_figures_dir / names[0])
    figure_payment_counts(con, cfg_figures_dir / names[1])
    figure_value_by_lifecycle(con, cfg_figures_dir / names[2])
    figure_tail_contribution(horizon, cfg_figures_dir / names[3])
    figure_renewal_offsets(schedule, cfg_figures_dir / names[4])
    figure_amount_stability(stability, cfg_figures_dir / names[5])
    return names
