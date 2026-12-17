"""Render public figures from curated figure_data.json (no M5 artifact reads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from customer_intelligence.public_figures import style


def load_figure_data(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _save(fig, out_base: Path, **savefig_kwargs) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), **savefig_kwargs)
    try:
        fig.savefig(out_base.with_suffix(".svg"), **savefig_kwargs)
    except TypeError:
        pass
    import matplotlib.pyplot as plt

    plt.close(fig)


def _fig_caption(fig, text: str, *, y: float = -0.02) -> None:
    fig.text(
        0.5,
        y,
        text,
        ha="center",
        va="top",
        fontsize=style.FONT_SIZE_CAPTION,
        color=style.COLOR_BLACK,
        wrap=True,
    )


def render_commercial_transition_shares(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = data["commercial_transition_shares"]
    style.apply_matplotlib_style()
    metrics = [
        ("customer_share_percent", "Share of customers"),
        ("sse_share_percent", "Share of squared error"),
        ("signed_bias_share_percent", "Share of net underprediction"),
    ]
    colors = [style.COLOR_BLUE, style.COLOR_VERMILLION, style.COLOR_GREEN]
    landmarks = [r["landmark"] for r in rows]
    x = np.arange(len(landmarks))
    width = 0.24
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
    ax.set_xticklabels([f"Day {lm}" for lm in landmarks])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of total (%)")
    ax.set_title("Customers who subsequently changed plan or price")
    ax.legend(loc="upper left", frameon=False)
    _fig_caption(
        fig,
        "Held-out direct boosting (D2) on remaining payments through day 180. "
        "Group membership is retrospective. Net underprediction share is the group's "
        "contribution to total signed underprediction, not its relative prediction error.",
        y=-0.08,
    )
    _save(fig, out_dir / "commercial_transition_shares")


def render_experimental_timeline(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    spec = data["experimental_timeline"]
    style.apply_matplotlib_style()
    fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 4.8))
    ax.set_xlim(0, spec["customer_age_axis_max"])
    ax.set_ylim(0, 3.4)
    ax.set_yticks([])
    ticks = spec.get("tick_ages", [0, 30, 60, 90, 120, 150, 180])
    ax.set_xticks(ticks)
    ax.set_xlabel("Days since acquisition")
    ax.set_title("Prediction windows from customer acquisition")

    conf = spec.get("confirmation_window", {"start_age": 150, "end_age": 180})
    # Shared confirmation band behind both rows
    ax.axvspan(
        conf["start_age"],
        conf["end_age"],
        color=style.COLOR_CONFIRM,
        alpha=0.12,
        zorder=0,
    )

    row_y = {30: 2.35, 60: 1.05}
    colors = style.LANDMARK_COLORS
    for row in spec["rows"]:
        lm = row["landmark"]
        y = row_y[lm]
        obs = row["observed_through_age"]
        pay_start = row.get("payments_start_exclusive", obs)
        pay = row["payments_horizon_age"]
        surv = row["survival_horizon_age"]
        c = colors[lm]
        ax.text(-2, y + 0.42, f"Day {lm}", fontweight="bold", color=c, ha="right", fontsize=10)

        # Observed history [0, landmark]
        ax.add_patch(
            Rectangle((0, y - 0.14), obs, 0.28, facecolor=c, alpha=0.40, edgecolor=c, zorder=2)
        )
        ax.text(
            obs / 2,
            y,
            "Observed history",
            ha="center",
            va="center",
            color=style.COLOR_BLACK,
            fontsize=8,
            zorder=3,
        )

        # Remaining payments (landmark, 180]
        ax.add_patch(
            Rectangle(
                (pay_start, y - 0.14),
                pay - pay_start,
                0.28,
                facecolor="none",
                edgecolor=c,
                linestyle="--",
                linewidth=1.6,
                zorder=2,
            )
        )
        mid_pay = (pay_start + pay) / 2
        ax.text(
            mid_pay,
            y,
            "Remaining payments → day 180",
            ha="center",
            va="center",
            fontsize=8,
            zorder=3,
        )

        # Survival through day 150
        ax.add_patch(
            Rectangle(
                (pay_start, y - 0.38),
                surv - pay_start,
                0.18,
                facecolor=style.COLOR_GRAY,
                alpha=0.35,
                edgecolor=style.COLOR_GRAY,
                zorder=2,
            )
        )
        ax.text(
            (pay_start + surv) / 2,
            y - 0.29,
            "Survival → day 150",
            ha="center",
            va="center",
            fontsize=7,
            zorder=3,
        )

    # Confirmation window label
    ax.text(
        (conf["start_age"] + conf["end_age"]) / 2,
        0.28,
        "Confirmation window for a day-150 event\n"
        "(effective churn at age t needs +30 days)",
        ha="center",
        va="center",
        fontsize=7.5,
        color=style.COLOR_BLACK,
    )
    ax.annotate(
        "",
        xy=(conf["end_age"], 0.55),
        xytext=(conf["start_age"], 0.55),
        arrowprops=dict(arrowstyle="<->", color=style.COLOR_CONFIRM, lw=1.4),
    )

    legend_handles = [
        Patch(facecolor=style.COLOR_BLUE, alpha=0.4, edgecolor=style.COLOR_BLUE, label="Observed history"),
        Patch(facecolor="none", edgecolor=style.COLOR_BLACK, linestyle="--", label="Remaining payments"),
        Patch(facecolor=style.COLOR_GRAY, alpha=0.35, edgecolor=style.COLOR_GRAY, label="Survival horizon"),
        Patch(facecolor=style.COLOR_CONFIRM, alpha=0.25, edgecolor=style.COLOR_CONFIRM, label="Confirmation (150–180)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False, fontsize=7.5, ncol=2)
    _fig_caption(
        fig,
        "Landmark-day payments are excluded from the remaining-payment target. "
        "Residual survival grids include day 0. Calendar partition dates are in the text.",
        y=-0.06,
    )
    _save(fig, out_dir / "experimental_timeline")


def render_heldout_mse_skill_F(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.gridspec import GridSpec

    block = data["heldout_mse_skill_F"]
    style.apply_matplotlib_style()
    models = [m for m in block["landmarks"]["30"] if m["model_key"] != "B0"]
    names = [m["display_name"] for m in models]
    keys = [m["model_key"] for m in models]
    x = np.arange(len(names))
    width = 0.36
    # Dedicated legend column to the right of the plotting area (fully outside data)
    fig = plt.figure(figsize=(style.FIG_WIDTH_IN + 1.2, 4.6))
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.0, 0.22],
        wspace=0.05,
        top=0.86,
        bottom=0.18,
        left=0.10,
        right=0.98,
    )
    ax = fig.add_subplot(gs[0, 0])
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.axis("off")
    all_skills: list[float] = []
    for offset, lm in enumerate((30, 60)):
        by_key = {m["model_key"]: m for m in block["landmarks"][str(lm)]}
        skills = [by_key[k]["mse_skill_percent"] for k in keys]
        all_skills.extend(skills)
        bars = ax.bar(
            x + (offset - 0.5) * width,
            skills,
            width,
            label=f"Day {lm}",
            color=style.LANDMARK_COLORS[lm],
        )
        for bar, val in zip(bars, skills):
            if abs(val) > 0.05:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.4,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=style.FONT_SIZE_ANNOT,
                )
    ax.axhline(0, color=style.COLOR_BLACK, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Reduction in MSE vs. historical mean (%)")
    ax.set_ylim(0, max(all_skills) * 1.12 + 1.0)
    fig.suptitle(
        "How much does each model reduce prediction error?",
        fontsize=style.FONT_SIZE_TITLE,
        y=0.96,
    )
    handles, labels_ = ax.get_legend_handles_labels()
    ax_leg.legend(
        handles,
        labels_,
        loc="center left",
        frameon=False,
        fontsize=style.FONT_SIZE_TICK,
    )
    _fig_caption(
        fig,
        "Held-out full mature population (F); remaining payments through day 180. "
        "Historical-mean baseline skill is zero by definition and omitted from the chart.",
        y=0.02,
    )
    # Avoid global savefig.bbox=tight collapsing the dedicated legend column
    _save(fig, out_dir / "heldout_mse_skill_F", bbox_inches=None, pad_inches=0.15)


def _forest_panel(
    ax,
    ax_txt,
    comparisons: list[dict[str, Any]],
    ids: list[str],
) -> None:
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
            elinewidth=1.4,
            capsize=3.5,
            markersize=5.5,
            zorder=3,
        )
        # Right-hand text column: point and Bonferroni CI
        ax_txt.text(
            0.0,
            i,
            f"{r['point']:+.2f}  [{r['bonferroni_ci_low']:+.2f}, {r['bonferroni_ci_high']:+.2f}]",
            va="center",
            ha="left",
            fontsize=style.FONT_SIZE_ANNOT,
            family="DejaVu Sans Mono",
            transform=ax_txt.get_yaxis_transform(),
        )
    ax.axvline(0, color=style.COLOR_BLACK, linewidth=0.9, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r["short_label"] for r in rows])
    ax.invert_yaxis()
    ax_txt.set_ylim(ax.get_ylim())
    ax_txt.axis("off")
    ax_txt.set_xlim(0, 1)


def render_primary_delta_rmse_forest(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    block = data["primary_delta_rmse_forest"]
    style.apply_matplotlib_style()
    fig = plt.figure(figsize=(style.FIG_WIDTH_IN + 1.4, 6.8))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[3.6, 1.55],
        height_ratios=[1.0, 1.55],
        hspace=0.38,
        wspace=0.08,
        left=0.42,
        right=0.98,
        top=0.92,
        bottom=0.12,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_top_txt = fig.add_subplot(gs[0, 1], sharey=ax_top)
    ax_bot = fig.add_subplot(gs[1, 0])
    ax_bot_txt = fig.add_subplot(gs[1, 1], sharey=ax_bot)

    _forest_panel(ax_top, ax_top_txt, block["comparisons"], block["panel_top_ids"])
    _forest_panel(ax_bot, ax_bot_txt, block["comparisons"], block["panel_bottom_ids"])

    ax_top.set_title("Baseline and landmark comparisons", fontsize=style.FONT_SIZE_TITLE)
    ax_bot.set_title("Model architecture comparisons", fontsize=style.FONT_SIZE_TITLE)
    ax_bot.set_xlabel("ΔRMSE (NTD) — panels use different horizontal scales")
    ax_top_txt.set_title("Point [Bonferroni CI]", fontsize=style.FONT_SIZE_ANNOT, loc="left")

    fig.suptitle(
        "Primary held-out ΔRMSE with Bonferroni-adjusted intervals",
        fontsize=style.FONT_SIZE_TITLE,
        y=0.98,
    )
    fig.text(
        0.42,
        0.02,
        "Negative favors the first model in each contrast. Zero reference shown in both panels.",
        ha="left",
        fontsize=style.FONT_SIZE_CAPTION,
        color=style.COLOR_BLACK,
    )
    _save(fig, out_dir / "primary_delta_rmse_forest")


def render_s2a_decomp(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = data["s2a_full_minus_temporal_decomp"]
    style.apply_matplotlib_style()
    groups = [(30, "validation"), (30, "heldout"), (60, "validation"), (60, "heldout")]
    labels = [
        f"Day {lm}\n{'Validation' if sp == 'validation' else 'Held-out'}" for lm, sp in groups
    ]
    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 5.0))
    a_vals, b_vals, d_vals = [], [], []
    for lm, sp in groups:
        rec = next(r for r in rows if r["landmark"] == lm and r["split"] == sp)
        a_vals.append(rec["A_prob_squared_diff"])
        b_vals.append(rec["B_cross_term"])
        d_vals.append(rec["Delta_MSE"])
    bars_a = ax.bar(
        x - width / 2, a_vals, width, label="Probability component", color=style.COLOR_BLUE
    )
    bars_b = ax.bar(
        x + width / 2, b_vals, width, label="Cross-term difference", color=style.COLOR_ORANGE
    )
    (tot_line,) = ax.plot(
        x,
        d_vals,
        linestyle="None",
        marker="D",
        color=style.COLOR_BLACK,
        label="Total ΔMSE",
        markersize=8,
        zorder=5,
    )
    for xi, dv in zip(x, d_vals):
        offset = 350 if dv >= 0 else -350
        va = "bottom" if dv >= 0 else "top"
        ax.text(
            xi,
            dv + offset,
            f"{dv:,.0f}",
            ha="center",
            va=va,
            fontsize=style.FONT_SIZE_ANNOT,
            color=style.COLOR_BLACK,
            fontweight="bold",
        )
    ax.axhline(0, color=style.COLOR_BLACK, linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("ΔMSE (NTD²)")
    ax.set_title("S2a Full − Temporal: monetary error decomposition", pad=28)
    ymin = min(min(a_vals), min(b_vals), min(d_vals))
    ymax = max(max(a_vals), max(b_vals), max(d_vals))
    pad = (ymax - ymin) * 0.18
    ax.set_ylim(ymin - pad, ymax + pad)
    fig.legend(
        handles=[bars_a, bars_b, tot_line],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=3,
        frameon=False,
        fontsize=style.FONT_SIZE_TICK,
    )
    _fig_caption(
        fig,
        "Diagnostic. Negative ΔMSE favors Full. The probability component favors Full in all "
        "four settings; the cross-term difference can reverse the monetary ordering. "
        "Held-out Day 60 nearly cancels (no established monetary advantage).",
        y=-0.08,
    )
    fig.subplots_adjust(top=0.78, bottom=0.20)
    _save(fig, out_dir / "s2a_full_minus_temporal_decomp")


def render_segment_sse(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    segments = data["segment_sse_contributions"]["segments"]
    style.apply_matplotlib_style()
    seg_labels = ["S", "R∖S", "F∖R"]
    fig, axes = plt.subplots(2, 2, figsize=(style.FIG_WIDTH_IN, 6.2), sharex=True, sharey=True)
    # Asymmetric common range: largest negative ~−12M, largest positive ~+239M
    xlim = (-40.0, 310.0)
    order = [
        (30, "D3 vs D2", "Day 30 — Two-part vs Direct boosting"),
        (60, "D3 vs D2", "Day 60 — Two-part vs Direct boosting"),
        (30, "Hybrid-S2a vs D2", "Day 30 — Hybrid (binary) vs Direct boosting"),
        (60, "Hybrid-S2a vs D2", "Day 60 — Hybrid (binary) vs Direct boosting"),
    ]
    for ax, (lm, contrast, title) in zip(axes.flat, order):
        block = next(s for s in segments if s["landmark"] == lm and s["contrast"] == contrast)
        # Keep S / R∖S / F∖R order matching seg_labels
        by_key = {p["segment_key"]: p for p in block["parts"]}
        ordered = [by_key["S"], by_key["R_minus_S"], by_key["F_minus_R"]]
        vals = [p["sse_improvement_million_ntd2"] for p in ordered]
        colors = [style.COLOR_GREEN if v >= 0 else style.COLOR_VERMILLION for v in vals]
        y = np.arange(len(seg_labels))
        ax.barh(y, vals, color=colors, alpha=0.88, height=0.65)
        ax.axvline(0, color=style.COLOR_BLACK, linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(seg_labels)
        ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=9)
        for i, p in enumerate(ordered):
            v = p["sse_improvement_million_ntd2"]
            share = p["population_share"] * 100.0
            share_txt = f"{share:.1f}% of F"
            if abs(v) < 0.05:
                ax.text(4.0, i, f"0  ({share_txt})", ha="left", va="center", fontsize=7.5)
            elif v >= 0:
                ax.text(
                    v + 6.0,
                    i,
                    f"{v:+.1f}M  ({share_txt})",
                    ha="left",
                    va="center",
                    fontsize=7.5,
                )
            else:
                # Place negative labels to the right of zero to avoid clipping into the axis
                ax.text(
                    4.0,
                    i,
                    f"{v:+.1f}M  ({share_txt})",
                    ha="left",
                    va="center",
                    fontsize=7.5,
                    color=style.COLOR_VERMILLION,
                )
    for ax in axes[1, :]:
        ax.set_xlabel("Signed SSE improvement (millions NTD²)")
    fig.suptitle(
        "Exploratory segment contributions to SSE reduction vs Direct boosting",
        y=0.98,
        fontsize=style.FONT_SIZE_TITLE,
    )
    _fig_caption(
        fig,
        "Post-hoc. Populations nest as S ⊆ R ⊆ F; plotted bars are the mutually exclusive "
        "parts F∖R, R∖S, and S. Positive favors the first model. Hybrid matches Direct "
        "boosting outside R (exact zero on F∖R). Day 30 gains concentrate in large S; "
        "Day 60 gains concentrate disproportionately in smaller R∖S.",
        y=-0.02,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    _save(fig, out_dir / "segment_sse_contributions")


def render_survival_ranking_calibration(data: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    block = data["survival_ranking_calibration_heldout"]
    style.apply_matplotlib_style()
    fig, (ax_cap, ax_cal) = plt.subplots(1, 2, figsize=(style.FIG_WIDTH_IN, 4.0))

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
        bars = ax_cap.bar(
            x + (offset - 0.5) * width,
            vals,
            width,
            label=f"Day {lm}",
            color=style.LANDMARK_COLORS[lm],
        )
        for bar, val in zip(bars, vals):
            ax_cap.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=style.FONT_SIZE_ANNOT,
            )
    ax_cap.plot(x, [10, 20], "k--", marker="x", label="Random", linewidth=1.2)
    ax_cap.set_xticks(x)
    ax_cap.set_xticklabels(["Top 10%", "Top 20%"])
    ax_cap.set_ylabel("H150 churn capture (%)")
    ax_cap.set_title("Ranking: H150 churn capture")
    ax_cap.set_ylim(0, 75)
    ax_cap.legend(frameon=False, fontsize=8)

    labels = []
    pred = []
    obs = []
    gaps = []
    for rec in block["landmarks"]:
        cal = rec["h150_calibration_in_the_large"]
        labels.append(f"Day {rec['landmark']}")
        pred.append(cal["mean_predicted_survival"] * 100)
        obs.append(cal["observed_survival"] * 100)
        gaps.append(cal["signed_gap_pp"])
    x2 = np.arange(len(labels))
    w = 0.35
    ax_cal.bar(x2 - w / 2, pred, w, label="Predicted survival", color=style.COLOR_SKY)
    ax_cal.bar(x2 + w / 2, obs, w, label="Observed survival", color=style.COLOR_GREEN)
    for i, g in enumerate(gaps):
        ax_cal.text(
            x2[i],
            max(pred[i], obs[i]) + 2.5,
            f"gap {g:+.1f} pp",
            ha="center",
            fontsize=style.FONT_SIZE_ANNOT,
        )
    ax_cal.set_xticks(x2)
    ax_cal.set_xticklabels(labels)
    ax_cal.set_ylabel("H150 survival (%)")
    ax_cal.set_ylim(0, 105)
    ax_cal.set_title("Calibration: predicted vs observed survival")
    ax_cal.legend(frameon=False, fontsize=8)
    _fig_caption(
        fig,
        "Held-out Full survival model on the risk set. Gap = predicted − observed survival "
        "(negative ⇒ overpredicted churn). Complementary Day-60 churn rates ≈ 19% predicted vs ≈ 12% observed.",
        y=-0.06,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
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
