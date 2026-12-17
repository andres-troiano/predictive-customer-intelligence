"""Render public figures from curated figure_data.json (no M5 artifact reads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from customer_intelligence.public_figures import style


def load_figure_data(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _save(fig, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"))
    try:
        fig.savefig(out_base.with_suffix(".svg"))
    except TypeError:
        pass
    import matplotlib.pyplot as plt

    plt.close(fig)


def render_commercial_transition_shares(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = data["commercial_transition_shares"]
    style.apply_matplotlib_style()
    metrics = [
        ("customer_share_percent", "Customer %"),
        ("sse_share_percent", "SSE %"),
        ("signed_bias_share_percent", "Signed bias %"),
    ]
    colors = [style.COLOR_BLUE, style.COLOR_VERMILLION, style.COLOR_GREEN]
    landmarks = [r["landmark"] for r in rows]
    x = np.arange(len(landmarks))
    width = 0.22
    fig, ax = plt.subplots(figsize=style.FIGSIZE_WIDE)
    for i, (key, label) in enumerate(metrics):
        vals = [r[key] for r in rows]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=colors[i])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.2,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=style.FONT_SIZE_ANNOT,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{lm}" for lm in landmarks])
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of total (common scale)")
    ax.set_title("Plan/price change group — D2 held-out error attribution")
    ax.legend(loc="upper left", frameon=False)
    _save(fig, out_dir / "commercial_transition_shares")


def render_experimental_timeline(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    spec = data["experimental_timeline"]
    style.apply_matplotlib_style()
    fig, ax = plt.subplots(figsize=style.FIGSIZE_WIDE)
    ax.set_xlim(0, spec["customer_age_axis_max"])
    ax.set_ylim(0, 3.2)
    ax.set_yticks([])
    ax.set_xlabel("Customer acquisition age (days)")
    ax.set_title("Experimental observation windows (schematic)")

    row_y = {30: 2.2, 60: 1.0}
    colors = style.LANDMARK_COLORS
    for row in spec["rows"]:
        lm = row["landmark"]
        y = row_y[lm]
        obs = row["observed_through_age"]
        pay = row["payments_horizon_age"]
        surv = row["survival_horizon_age"]
        c = colors[lm]
        ax.text(2, y + 0.35, f"L{lm}", fontweight="bold", color=c)
        ax.add_patch(
            Rectangle((0, y - 0.12), obs, 0.24, facecolor=c, alpha=0.35, edgecolor=c)
        )
        ax.text(obs / 2, y, "observed", ha="center", va="center", color=style.COLOR_BLACK, fontsize=8)
        ax.add_patch(
            Rectangle(
                (obs,
                 y - 0.12),
                pay - obs,
                0.24,
                facecolor="none",
                edgecolor=c,
                linestyle="--",
                linewidth=1.5,
            )
        )
        ax.text((obs + pay) / 2, y, "payments →180", ha="center", va="center", fontsize=8)
        ax.add_patch(
            Rectangle(
                (obs, y - 0.28),
                surv - obs,
                0.16,
                facecolor=style.COLOR_GRAY,
                alpha=0.25,
                edgecolor=style.COLOR_GRAY,
            )
        )
        ax.text((obs + surv) / 2, y - 0.2, "survival →150", ha="center", va="center", fontsize=7)

    grace = spec["grace_days_after_event"]
    ax.annotate(
        "",
        xy=(175 + grace, 0.25),
        xytext=(175, 0.25),
        arrowprops=dict(arrowstyle="<->", color=style.COLOR_BLACK),
    )
    ax.text(175 + grace / 2, 0.45, f"+{grace}d grace after event", ha="center", fontsize=8)
    _save(fig, out_dir / "experimental_timeline")


def render_heldout_mse_skill_F(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    block = data["heldout_mse_skill_F"]
    style.apply_matplotlib_style()
    models = block["landmarks"]["30"]
    names = [m["display_name"] for m in models]
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=style.FIGSIZE_WIDE)
    for offset, lm in enumerate((30, 60)):
        skills = [m["mse_skill_percent"] for m in block["landmarks"][str(lm)]]
        bars = ax.bar(
            x + (offset - 0.5) * width,
            skills,
            width,
            label=f"L{lm}",
            color=style.LANDMARK_COLORS[lm],
        )
        for bar, val in zip(bars, skills):
            if val > 0.5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=style.FONT_SIZE_ANNOT,
                )
    ax.axhline(0, color=style.COLOR_BLACK, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("MSE skill vs historical mean (%)")
    ax.set_title("Held-out monetary skill on F (H180)")
    ax.legend(frameon=False)
    _save(fig, out_dir / "heldout_mse_skill_F")


def _forest_panel(ax, comparisons: list[dict[str, Any]], ids: list[str]) -> None:
    rows = [c for c in comparisons if c["id"] in ids]
    rows.sort(key=lambda r: ids.index(r["id"]))
    y = list(range(len(rows)))
    for i, r in enumerate(rows):
        ax.errorbar(
            r["point"],
            i,
            xerr=[[r["point"] - r["bonferroni_ci_low"]], [r["bonferroni_ci_high"] - r["point"]]],
            fmt="o",
            color=style.COLOR_BLUE,
            ecolor=style.COLOR_GRAY,
            capsize=3,
        )
        label = f"{r['point']:.2f}"
        if r["id"] == "P8":
            label = f"{r['point']:.2f}"
        ax.text(
            max(r["bonferroni_ci_high"], r["point"]) + 1.5,
            i,
            label,
            va="center",
            fontsize=style.FONT_SIZE_ANNOT,
        )
    ax.axvline(0, color=style.COLOR_BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels([r["short_label"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("ΔRMSE (NTD)")


def render_primary_delta_rmse_forest(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    block = data["primary_delta_rmse_forest"]
    style.apply_matplotlib_style()
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=style.FIGSIZE_TALL, sharex=False)
    fig.subplots_adjust(hspace=0.35)
    _forest_panel(ax_top, block["comparisons"], block["panel_top_ids"])
    _forest_panel(ax_bot, block["comparisons"], block["panel_bottom_ids"])
    ax_top.set_title("Primary held-out ΔRMSE (Bonferroni CI)")
    ax_bot.text(
        0.0,
        -0.18,
        "Negative favors first model in each label",
        transform=ax_bot.transAxes,
        fontsize=style.FONT_SIZE_ANNOT,
        color=style.COLOR_GRAY,
    )
    _save(fig, out_dir / "primary_delta_rmse_forest")


def render_s2a_decomp(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = data["s2a_full_minus_temporal_decomp"]
    style.apply_matplotlib_style()
    groups = [(30, "validation"), (30, "heldout"), (60, "validation"), (60, "heldout")]
    labels = [f"L{lm}\n{sp}" for lm, sp in groups]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=style.FIGSIZE_WIDE)
    a_vals, b_vals, d_vals = [], [], []
    for lm, sp in groups:
        rec = next(r for r in rows if r["landmark"] == lm and r["split"] == sp)
        a_vals.append(rec["A_prob_squared_diff"])
        b_vals.append(rec["B_cross_term"])
        d_vals.append(rec["Delta_MSE"])
    ax.bar(x - width / 2, a_vals, width, label="A (prob² diff)", color=style.COLOR_BLUE)
    ax.bar(x + width / 2, b_vals, width, label="B (cross term)", color=style.COLOR_ORANGE)
    ax.plot(x, d_vals, "D", color=style.COLOR_VERMILLION, label="ΔMSE sum", markersize=7)
    ax.axhline(0, color=style.COLOR_BLACK, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("NTD²")
    ax.set_title("S2a Full − Temporal decomposition")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    _save(fig, out_dir / "s2a_full_minus_temporal_decomp")


def render_segment_sse(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    segments = data["segment_sse_contributions"]["segments"]
    style.apply_matplotlib_style()
    seg_labels = ["S", "R∖S", "F∖R"]
    fig, axes = plt.subplots(2, 2, figsize=(style.FIG_WIDTH_IN, 6.0), sharey=True)
    vmax = max(
        abs(p["sse_improvement_million_ntd2"])
        for s in segments
        for p in s["parts"]
    )
    order = [
        (30, "D3 vs D2"),
        (60, "D3 vs D2"),
        (30, "Hybrid-S2a vs D2"),
        (60, "Hybrid-S2a vs D2"),
    ]
    for ax, (lm, contrast) in zip(axes.flat, order):
        block = next(s for s in segments if s["landmark"] == lm and s["contrast"] == contrast)
        vals = [p["sse_improvement_million_ntd2"] for p in block["parts"]]
        colors = [style.COLOR_GREEN if v >= 0 else style.COLOR_VERMILLION for v in vals]
        y = np.arange(len(seg_labels))
        ax.barh(y, vals, color=colors, alpha=0.85)
        ax.axvline(0, color=style.COLOR_BLACK, linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(seg_labels)
        ax.set_xlim(-vmax * 1.15, vmax * 1.15)
        ax.set_title(f"L{lm} — {contrast}")
        for i, p in enumerate(block["parts"]):
            txt = f"{p['sse_improvement_million_ntd2']:.1f}M\nn={p['n']:,}"
            ha = "left" if p["sse_improvement_million_ntd2"] >= 0 else "right"
            xpos = p["sse_improvement_million_ntd2"]
            ax.text(
                xpos,
                i,
                txt,
                ha=ha,
                va="center",
                fontsize=7,
            )
    axes[1, 0].set_xlabel("Signed SSE improvement (millions NTD²)")
    axes[1, 1].set_xlabel("Signed SSE improvement (millions NTD²)")
    fig.suptitle("Segment SSE improvement vs D2 (held-out F)", y=1.02)
    fig.tight_layout()
    _save(fig, out_dir / "segment_sse_contributions")


def render_survival_ranking_calibration(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    block = data["survival_ranking_calibration_heldout"]
    style.apply_matplotlib_style()
    fig, (ax_cap, ax_cal) = plt.subplots(1, 2, figsize=(style.FIG_WIDTH_IN, 3.8))

    fracs = [0.1, 0.2]
    x = np.arange(len(fracs))
    width = 0.28
    for offset, lm in enumerate((30, 60)):
        rec = next(r for r in block["landmarks"] if r["landmark"] == lm)
        full_caps = {
            t["target_fraction"]: t["capture_percent"]
            for t in rec["h150_targeting"]["full"]
        }
        vals = [full_caps[f] for f in fracs]
        ax_cap.bar(
            x + (offset - 0.5) * width,
            vals,
            width,
            label=f"L{lm} Full",
            color=style.LANDMARK_COLORS[lm],
        )
    ax_cap.plot(x, [10, 20], "k--", marker="x", label="Random", linewidth=1)
    ax_cap.set_xticks(x)
    ax_cap.set_xticklabels(["Top 10%", "Top 20%"])
    ax_cap.set_ylabel("H150 churn capture (%)")
    ax_cap.set_title("Risk ranking (held-out Full)")
    ax_cap.legend(frameon=False, fontsize=8)

    labels = []
    pred = []
    obs = []
    gaps = []
    for rec in block["landmarks"]:
        cal = rec["h150_calibration_in_the_large"]
        labels.append(f"L{rec['landmark']}")
        pred.append(cal["mean_predicted_survival"] * 100)
        obs.append(cal["observed_survival"] * 100)
        gaps.append(cal["signed_gap_pp"])
    x2 = np.arange(len(labels))
    w = 0.35
    ax_cal.bar(x2 - w / 2, pred, w, label="Predicted H150 survival", color=style.COLOR_SKY)
    ax_cal.bar(x2 + w / 2, obs, w, label="Observed H150 survival", color=style.COLOR_GREEN)
    for i, g in enumerate(gaps):
        ax_cal.text(
            x2[i],
            max(pred[i], obs[i]) + 2,
            f"gap {g:+.1f} pp",
            ha="center",
            fontsize=style.FONT_SIZE_ANNOT,
        )
    ax_cal.set_xticks(x2)
    ax_cal.set_xticklabels(labels)
    ax_cal.set_ylabel("Survival (%)")
    ax_cal.set_ylim(0, 100)
    ax_cal.set_title("Calibration in the large (H150)")
    ax_cal.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, out_dir / "survival_ranking_calibration_heldout")


_RENDERERS = (
    render_commercial_transition_shares,
    render_experimental_timeline,
    render_heldout_mse_skill_F,
    render_primary_delta_rmse_forest,
    render_s2a_decomp,
    render_segment_sse,
    render_survival_ranking_calibration,
)


def render_all_figures(
    figure_data: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    written = []
    for fn in _RENDERERS:
        fn(figure_data, output_dir)
        written.append(fn.__name__.replace("render_", ""))
    return {"ok": True, "output_dir": str(output_dir), "renderers": written}