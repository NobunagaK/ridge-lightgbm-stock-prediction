"""Create compact report figures from verified, frozen experiment traces.

Run with Python and Matplotlib. No fitting, inference or market access occurs.
Each PDF is 16 cm wide, with fonts sized for inclusion near its natural width.
"""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[2] / "results" / "stock-ranking-02"
MODEL_NAMES = {
    "R3": "Ridge F3", "L3": "LightGBM F3",
    "B1": "20-day momentum", "B2": "All-stock equal weight",
}
STYLES = {
    "R3": ("#2166ac", "-"), "L3": ("#b35806", "--"),
    "B1": ("#00796b", "-."), "B2": ("#505050", ":"),
}


def read_trace(relative_path: str) -> list[dict]:
    checksums = json.loads((EVIDENCE / "evidence/source_hashes.json").read_text())
    content = (EVIDENCE / relative_path).read_bytes()
    expected = checksums["original_file_sha256"][relative_path]
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Archived evidence checksum mismatch: {relative_path}")
    return list(csv.DictReader(io.StringIO(content.decode())))


def date(value: str) -> datetime:
    return datetime.fromisoformat(value)


def require_close(actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Trace values disagree: {actual} versus {expected}")


def clean_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("0.65")
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(length=2.5, color="0.55", pad=2)


def half_year_ticks(ax) -> None:
    ticks = [date(value) for value in
             ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01")]
    ax.set_xticks(ticks, ["Jan 2024", "Jul 2024", "Jan 2025", "Jul 2025"])


def save(fig, filename: str, title: str) -> None:
    # Stable metadata makes repeated generation byte reproducible.
    fig.savefig(HERE / filename, metadata={
        "Title": title, "Creator": "plot_mainline_figures.py",
        "CreationDate": None, "ModDate": None,
    })
    plt.close(fig)
    print(HERE / filename)


def timeline() -> None:
    rows = read_trace("trace/F1_schedule.csv")
    expected = {
        **{f"V{i} training": ("2016-01-01", f"{2019+i}-01-01", "training")
           for i in range(1, 5)},
        **{f"V{i} validation": (f"{2019+i}-01-01", f"{2020+i}-01-01", "validation")
           for i in range(1, 5)},
        "Final fit": ("2016-01-01", "2024-01-01", "training"),
        "Controlled test": ("2024-01-01", "2026-01-01", "test"),
    }
    observed = {row["phase"]: (row["start"], row["end_exclusive"], row["kind"])
                for row in rows}
    if len(rows) != 10 or observed != expected:
        raise ValueError("Unexpected registered development/holdout windows")

    fig, ax = plt.subplots(figsize=(16 / 2.54, 4.8 / 2.54))
    fig.subplots_adjust(left=.18, right=.98, bottom=.24, top=.80)
    colors = {"training": "#adc4d7", "validation": "#e0ad59", "test": "#43596b"}
    hatches = {"training": "", "validation": "///", "test": ".."}
    for row in rows:
        y = 5 - int(row["phase"][1]) if row["phase"].startswith("V") else 0
        start, end = mdates.date2num([date(row["start"]), date(row["end_exclusive"])])
        ax.barh(y, end - start, left=start, height=.65,
                color=colors[row["kind"]], hatch=hatches[row["kind"]],
                edgecolor="0.35", linewidth=.45)
    ax.set_yticks([4, 3, 2, 1, 0], ["V1", "V2", "V3", "V4", "Final fit / test"])
    years = range(2016, 2027, 2)
    ax.set_xticks([date(f"{year}-01-01") for year in years], [str(year) for year in years])
    ax.set_xlim(date("2015-11-01"), date("2026-02-01"))
    ax.set_ylim(-.65, 4.65)
    ax.axvline(date("2024-01-01"), color="0.4", linewidth=.7, linestyle="--", zorder=0)
    ax.tick_params(axis="y", length=0, pad=5)
    clean_axes(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor=colors[kind], edgecolor="0.35", hatch=hatches[kind],
                     label=label) for kind, label in
               (("training", "Training"), ("validation", "Validation"), ("test", "Holdout"))]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(.58, 1.0), handlelength=1.5, columnspacing=2)
    fig.text(.5, .025, "Choices frozen before holdout access; labels mature before each cutoff.",
             ha="center", va="bottom", fontsize=8)
    save(fig, "validation_timeline.pdf", "Registered validation and holdout data windows")


def weekly_ic() -> None:
    rows = read_trace("trace/F2_weekly.csv")
    paired = read_trace("trace/T4_weekly.csv")
    paired_by_date = {row["signal_session"]: row for row in paired}
    if len(rows) != 208 or len(paired) != 104 or len(paired_by_date) != 104:
        raise ValueError("Expected 104 shared weeks for each of two models")

    fig, axes = plt.subplots(2, 1, figsize=(16 / 2.54, 6.9 / 2.54), sharex=True)
    fig.subplots_adjust(left=.11, right=.985, bottom=.18, top=.86, hspace=.18)
    for ax, specification in zip(axes, ("R3", "L3")):
        part = sorted((row for row in rows if row["specification"] == specification),
                      key=lambda row: row["signal_session"])
        if len(part) != 104 or any(row["rank_status"] != "ok" for row in part):
            raise ValueError("Incomplete weekly Rank IC trace")
        values = [float(row["rank_ic"]) for row in part]
        if max(map(abs, values)) >= .8:
            raise ValueError("Weekly IC exceeds the shared plotting range")
        rolling = []
        for i, row in enumerate(part):
            require_close(values[i], float(paired_by_date[row["signal_session"]][f"{specification}_rank_ic"]))
            if i < 12:
                if row["rolling_ic_13"]:
                    raise ValueError("Rolling trace must retain its initial 12 missing values")
                rolling.append(float("nan"))
            else:
                rolling.append(float(row["rolling_ic_13"]))
                require_close(rolling[-1], mean(values[i - 12:i + 1]))
        dates = [date(row["signal_session"]) for row in part]
        ax.plot(dates, values, color="0.60", linewidth=.7, zorder=2)
        ax.plot(dates, rolling, color="#174d6d", linewidth=1.35, zorder=3)
        ax.axhline(0, color="0.35", linewidth=.6, zorder=1)
        ax.set_ylim(-.8, .8)
        ax.set_yticks([-.5, 0, .5])
        ax.text(.01, .96, MODEL_NAMES[specification], transform=ax.transAxes,
                fontsize=8.5, va="top", weight="bold")
        ax.set_ylabel("Rank IC", labelpad=3)
        ax.set_xlim(dates[0], dates[-1])
        clean_axes(ax)
    half_year_ticks(axes[-1])
    axes[-1].set_xlabel("Signal date", labelpad=3)
    fig.text(.11, .98, "104 paired holdout weeks", va="top", weight="bold", fontsize=9)
    fig.legend(handles=[Line2D([], [], color="0.60", linewidth=.7, label="Weekly IC"),
                        Line2D([], [], color="#174d6d", linewidth=1.35, label="13-week trailing mean")],
               ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(.995, 1.01),
               handlelength=2, columnspacing=1.2, fontsize=8)
    save(fig, "weekly_rank_ic.pdf", "Holdout weekly Rank IC and registered 13-week trailing means")


def portfolio_paths() -> None:
    rows = read_trace("trace/F3_paths.csv")
    summaries = read_trace("tables/T5.csv")
    totals = {row["specification"]: row for row in summaries if row["cost_bps"] == "10"}
    if len(rows) != 2004 or set(totals) != set(MODEL_NAMES):
        raise ValueError("Expected four complete registered 10 bp accounts")

    fig, axes = plt.subplots(2, 1, figsize=(16 / 2.54, 5.6 / 2.54), sharex=True)
    fig.subplots_adjust(left=.12, right=.985, bottom=.25, top=.80, hspace=.18)
    all_nav, all_drawdown = [], []
    for specification, label in MODEL_NAMES.items():
        # Preserve initial-open/close ordering when both share a session date.
        part = [row for row in rows if row["specification"] == specification]
        if (len(part) != 501 or part[0]["event"] != "initial_open"
                or part[-1]["event"] != "final_open"
                or part[0]["session"] != "2024-01-02"
                or part[-1]["session"] != "2025-12-29"
                or any(row["cost_bps"] != "10" or row["status"] != "ok" for row in part)):
            raise ValueError(f"Incomplete account lifecycle for {specification}")
        dates = [date(row["session"]) for row in part]
        if dates != sorted(dates):
            raise ValueError("Account trace must remain chronologically ordered")
        nav = [float(row["nav"]) for row in part]
        drawdown = [float(row["drawdown"]) for row in part]
        require_close(nav[0], 1)
        require_close(float(part[-1]["holdings_value"]), 0)
        require_close(float(part[-1]["cash"]), nav[-1])
        require_close(nav[-1], float(totals[specification]["final_nav"]))
        require_close(nav[-1] - 1, float(totals[specification]["cumulative_return"]))
        require_close(-min(drawdown), float(totals[specification]["max_drawdown"]))
        peak = nav[0]
        for wealth, decline in zip(nav, drawdown):
            peak = max(peak, wealth)
            require_close(decline, wealth / peak - 1)
        color, linestyle = STYLES[specification]
        for ax, values in zip(axes, (nav, [100 * value for value in drawdown])):
            ax.plot(dates, values, color=color, linestyle=linestyle, linewidth=1.05, label=label)
            ax.plot(dates[-1], values[-1], marker="o", color=color, markersize=2.5)
        all_nav.extend(nav)
        all_drawdown.extend(100 * value for value in drawdown)
    axes[0].set_ylim(min(all_nav) - .035, max(all_nav) + .035)
    axes[0].set_yticks([1, 1.25, 1.5])
    axes[0].set_ylabel("Wealth", labelpad=3)
    axes[0].text(.01, .96, "Initial wealth = 1", transform=axes[0].transAxes,
                 fontsize=8, va="top")
    axes[1].set_ylim(min(all_drawdown) - 1.5, 1.5)
    axes[1].set_yticks([-20, -10, 0])
    axes[1].set_ylabel("Drawdown (%)", labelpad=3)
    axes[1].axhline(0, color="0.65", linewidth=.5)
    for ax in axes:
        ax.set_xlim(date("2024-01-02"), date("2026-01-04"))
        clean_axes(ax)
    half_year_ticks(axes[-1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper center",
               bbox_to_anchor=(.56, 1.02), columnspacing=2, handlelength=2.5, fontsize=8)
    fig.text(.5, .025, "2 Jan 2024 open → 29 Dec 2025 open liquidation · 10 bp per buy and sale",
             ha="center", va="bottom", fontsize=8)
    save(fig, "portfolio_cost_paths.pdf", "Complete account wealth and drawdown at 10 bp")


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.labelsize": 8.5, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "pdf.fonttype": 42,
                         "axes.unicode_minus": True, "hatch.linewidth": .45})
    timeline()
    weekly_ic()
    portfolio_paths()
    print("Verified 10 schedule windows, 208 model-weeks, 104 paired weeks, and 2,004 account events.")


if __name__ == "__main__":
    main()
