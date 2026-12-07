"""Plot the archived primary holdout intervals without recomputing inference.

Run from any directory with Python and Matplotlib installed. The PDF has a fixed
16.0 by 4.0 cm page, suitable for inclusion at its natural size in both reports.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[2] / "results" / "stock-ranking-02"
OUTPUT = HERE / "powell_holdout_intervals.pdf"


def read_verified(relative_path: str) -> dict:
    """Check each input against the archived original-file checksum."""
    checksums = json.loads((EVIDENCE / "evidence/source_hashes.json").read_text())
    content = (EVIDENCE / relative_path).read_bytes()
    expected = checksums["original_file_sha256"][relative_path]
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Archived evidence checksum mismatch: {relative_path}")
    return json.loads(content)


def primary_intervals() -> list[dict]:
    """Bind H1/H2 to method names and retain only registered eight-week CIs."""
    bootstrap = read_verified("extension/bootstrap_results.json")
    outcomes = read_verified("extension/outcomes.json")
    comparisons = {row["comparison"]: row for row in outcomes["primary_comparisons"]}
    if (bootstrap["primary_block_length"], bootstrap["confidence"]) != (8, 0.975):
        raise ValueError("Expected the registered eight-week 97.5% intervals")
    rows = []
    for hypothesis, method in (("H1", "E-PG"), ("H2", "E-SPSA")):
        interval = bootstrap["comparisons"][hypothesis]["8"]
        comparison = comparisons[hypothesis]
        if (comparison["method"], comparison["reference"]) != (method, "C-SUP"):
            raise ValueError(f"Unexpected comparison mapping for {hypothesis}")
        if (interval["status"], interval["block_length"], interval["confidence"],
                interval["repetitions"], interval["paired_week_count"]) != (
                "ok", 8, 0.975, 5000, 104):
            raise ValueError(f"Unexpected primary interval metadata for {method}")
        if not math.isclose(interval["point_estimate"], comparison["point_estimate"],
                            rel_tol=0, abs_tol=1e-14):
            raise ValueError(f"Point estimate disagrees with outcome for {method}")
        if not all(math.isfinite(interval[key]) for key in
                   ("lower", "point_estimate", "upper")):
            raise ValueError(f"Nonfinite interval for {method}")
        rows.append({"method": method, **interval})
    if rows[0]["resampling_indices_sha256"] != rows[1]["resampling_indices_sha256"]:
        raise ValueError("The two comparisons must use shared bootstrap draws")
    return rows


def main() -> None:
    rows = primary_intervals()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    })
    fig, ax = plt.subplots(figsize=(16 / 2.54, 4 / 2.54))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.32, top=0.79)
    fig.text(0.13, 0.94, "2024–2025 holdout", weight="bold", va="top")
    fig.text(0.98, 0.94, "97.5% intervals · 8-week blocks", ha="right", va="top")

    for y, row, marker, face in zip((1, 0), rows, ("o", "s"), ("black", "white")):
        mean, lower, upper = (row[key] for key in ("point_estimate", "lower", "upper"))
        ax.errorbar(mean, y, xerr=[[mean - lower], [upper - mean]],
                    fmt=marker, markersize=5.2, markerfacecolor=face,
                    markeredgecolor="black", markeredgewidth=1.1,
                    color="0.25", elinewidth=1.3, capsize=3, capthick=1.0,
                    zorder=3)
        ax.annotate(f"{mean:.5f}".replace("-", "−"), (mean, y),
                    xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

    # Bounds include the entire archived intervals, with padding for their caps.
    lower = min(0, *(row["lower"] for row in rows))
    upper = max(0, *(row["upper"] for row in rows))
    padding = 0.07 * (upper - lower)
    ax.set_xlim(lower - padding, upper + padding)
    ax.set_ylim(-0.48, 1.58)
    ax.set_yticks([1, 0], [row["method"] for row in rows])
    ax.set_xticks([-0.05, -0.04, -0.03, -0.02, -0.01, 0, 0.01])
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f"{value:.2f}".replace("-", "−") if value else "0"))
    ax.axvline(0, color="0.4", linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax.set_xlabel("Mean Rank IC difference from C-SUP", labelpad=4)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, color="0.5", pad=3)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("0.65")
    ax.spines["bottom"].set_linewidth(0.6)

    # Fixed metadata avoids embedding a new timestamp in an unchanged figure.
    fig.savefig(OUTPUT, metadata={
        "Title": "Powell holdout Rank IC differences from C-SUP",
        "Subject": "104 paired weeks; five-seed means; 5,000 paired bootstrap draws",
        "Creator": "plot_powell_intervals.py",
        "CreationDate": None,
        "ModDate": None,
    })
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
