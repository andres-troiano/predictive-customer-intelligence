"""Private scientific figures for M4.E."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def fig_f_rmse_skill(table_f: list[dict[str, Any]], path: Path) -> None:
    models = ["B0", "D1", "D2", "D3", "Hybrid-S2a", "Hybrid-S2b"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ("rmse", "mse_skill"), ("RMSE (NTD)", "MSE Skill vs B0")):
        for L, marker in ((30, "o"), (60, "s")):
            xs, ys = [], []
            for i, m in enumerate(models):
                row = next(r for r in table_f if r["model_id"] == m and r["landmark_days"] == L)
                xs.append(i)
                ys.append(row[metric] if row[metric] is not None else 0.0)
            ax.plot(xs, ys, marker=marker, label=f"L{L}")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.suptitle("F population — H180 operational models")
    _savefig(path)


def fig_bootstrap_forest(primary: list[dict[str, Any]], path: Path) -> None:
    labels = []
    points = []
    los = []
    his = []
    for row in primary:
        labels.append(row["label"])
        points.append(row["delta_rmse_point"])
        los.append(row["ci95_low"])
        his.append(row["ci95_high"])
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hlines(y, los, his, color="0.4")
    ax.plot(points, y, "o", color="C0")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("ΔRMSE = RMSE_A − RMSE_B (NTD); negative favors A")
    ax.set_title("Primary paired bootstrap (95% percentile CI)")
    _savefig(path)


def fig_calibration(groups_by_model: dict[str, list[dict]], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, groups in groups_by_model.items():
        x = [g["mean_predicted"] for g in groups]
        y = [g["mean_actual"] for g in groups]
        s = [max(20, g["n"] / 50) for g in groups]
        ax.scatter(x, y, s=s, alpha=0.7, label=name)
    lims = ax.get_xlim()
    ax.plot(lims, lims, "k--", lw=0.8, label="identity")
    ax.set_xlabel("Mean predicted remaining (NTD)")
    ax.set_ylabel("Mean observed remaining (NTD)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    _savefig(path)


def fig_capture_curves(curves: dict[str, list[dict]], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, rows in curves.items():
        xs = [r["fraction"] for r in rows]
        ys = [r["capture"] for r in rows]
        ax.plot(xs, ys, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="random")
    ax.set_xlabel("Budget fraction (by predicted remaining value)")
    ax.set_ylabel("Value Capture (share of actual remaining)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    _savefig(path)


def fig_cohort_errors(cohort_rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, L in zip(axes, (30, 60)):
        rows = [r for r in cohort_rows if r["landmark_days"] == L and r["model_id"] == "D2"]
        months = [r["acquisition_month"] for r in rows]
        signed = [r["signed_error_remaining"] for r in rows]
        ax.bar(range(len(months)), signed)
        ax.set_xticks(range(len(months)))
        ax.set_xticklabels(months, rotation=30, ha="right")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"D2 cohort signed error L{L}")
        ax.set_ylabel("Aggregate signed error (NTD)")
    fig.suptitle("Monthly cohort remaining-payment signed errors (F)")
    _savefig(path)


def fig_error_concentration(conc: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    models = list(conc.keys())
    top1 = [conc[m]["share_sse_top_1pct"] for m in models]
    top5 = [conc[m]["share_sse_top_5pct"] for m in models]
    x = np.arange(len(models))
    ax.bar(x - 0.15, top1, 0.3, label="Top 1% |e| SSE share")
    ax.bar(x + 0.15, top5, 0.3, label="Top 5% |e| SSE share")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Share of total SSE")
    ax.set_title("Error concentration (F H180, L30)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    _savefig(path)


def fig_r_comparison(table_r: list[dict], path: Path) -> None:
    models = ["B0-R", "D2", "D3", "D2-R", "S2a-Full", "S2b-Full"]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.35
    for i, L in enumerate((30, 60)):
        ys = []
        for m in models:
            row = next(r for r in table_r if r["model_id"] == m and r["landmark_days"] == L)
            ys.append(row["rmse"])
        ax.bar(np.arange(len(models)) + i * width, ys, width, label=f"L{L}")
    ax.set_xticks(np.arange(len(models)) + width / 2)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("RMSE (NTD)")
    ax.set_title("R population — H180 survival-conditioned comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    _savefig(path)


def fig_full_vs_temporal(decomp: dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, L in zip(axes, ("30", "60")):
        d = decomp[L]["full_minus_temporal"]
        ax.bar(
            ["MSE_F−MSE_T", "prob² term", "cross term"],
            [d["mse_diff"], d["prob_squared_term"], d["cross_compensation_term"]],
        )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"S2a Full−Temporal MSE L{L}")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Probability-source MSE decomposition (R)")
    _savefig(path)


def fig_expire_case(expire: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = []
    rmses = []
    for L in ("30", "60"):
        for stratum in ("r_eq_0", "r_gt_0"):
            labels.append(f"L{L} {stratum}")
            rmses.append(expire[L][stratum]["S2a-Full"]["rmse"])
    ax.bar(range(len(labels)), rmses)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("S2a-Full RMSE (NTD)")
    ax.set_title("Expiration-at-landmark case study (R)")
    ax.grid(True, axis="y", alpha=0.3)
    _savefig(path)


def fig_h150_s1(table_s150: list[dict], path: Path) -> None:
    models = ["B0-150", "D2-150", "S1-KM", "S1-Temporal", "S1-Full"]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.35
    for i, L in enumerate((30, 60)):
        ys = [
            next(r for r in table_s150 if r["model_id"] == m and r["landmark_days"] == L)["rmse"]
            for m in models
        ]
        ax.bar(np.arange(len(models)) + i * width, ys, width, label=f"L{L}")
    ax.set_xticks(np.arange(len(models)) + width / 2)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("RMSE (NTD)")
    ax.set_title("S population — H150 renewal experiment (separate estimand)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    _savefig(path)
