"""First exploratory chart: blunder rate by remaining clock time.

Usage:
    python src/blunderrisk/explore.py data/processed/<file>_labeled.parquet
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import polars as pl

BREAKS = [10, 20, 30, 60, 120, 300]
LABELS = ["0-10s", "10-20s", "20-30s", "30-60s", "1-2 min", "2-5 min", "5+ min"]

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e3e3e3"


def bucket_index(col):
    """Position (0..6) of the clock bucket a reading falls in."""
    expr = pl.when(pl.col(col) <= BREAKS[0]).then(0)
    for i, edge in enumerate(BREAKS[1:], start=1):
        expr = expr.when(pl.col(col) <= edge).then(i)
    return expr.otherwise(len(BREAKS))


def rate_by_clock(df):
    """Blunder rate, count, and standard error for each clock-remaining bucket."""
    d = df.filter(pl.col("is_blunder").is_not_null() & pl.col("clock_sec").is_not_null())
    d = d.with_columns(
        bucket_index("clock_sec").alias("idx"),
        pl.col("is_blunder").cast(pl.Float64).alias("b"),
    )
    out = d.group_by("idx").agg(pl.col("b").mean().alias("rate"), pl.len().alias("n"))
    out = out.with_columns(
        ((pl.col("rate") * (1 - pl.col("rate")) / pl.col("n")).sqrt()).alias("se"),
        pl.col("idx").map_elements(lambda i: LABELS[i], return_dtype=pl.Utf8).alias("bucket"),
    )
    return out.sort("idx")


def plot(stats, out_path):
    names = stats["bucket"].to_list()
    rates = (stats["rate"] * 100).to_list()
    errs = (stats["se"] * 100 * 1.96).to_list()
    counts = stats["n"].to_list()

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    ax.bar(names, rates, width=0.62, color=BLUE, yerr=errs,
           error_kw={"ecolor": MUTED, "elinewidth": 1.2, "capsize": 3})
    for i, (r, e) in enumerate(zip(rates, errs)):
        ax.text(i, r + e + 0.25, f"{r:.1f}%", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{nm}\nn={n:,}" for nm, n in zip(names, counts)],
                       fontsize=8.5, color=MUTED)
    ax.set_xlabel("Time left on the player's clock after the move", color=MUTED, fontsize=9.5)
    ax.set_ylabel("Moves that are blunders (%)", color=MUTED, fontsize=9.5)
    ax.set_title("Blunder rate by time left on the clock", loc="left",
                 color=INK, fontsize=13, fontweight="bold", pad=12)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(r + e for r, e in zip(rates, errs)) * 1.18)
    fig.text(0.01, 0.01, "Whiskers show 95% confidence intervals.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")


def main(path):
    stats = rate_by_clock(pl.read_parquet(path))
    print(stats.select("bucket", "n", (pl.col("rate") * 100).round(2).alias("blunder_%")))
    out = "reports/blunder_by_clock.png"
    plot(stats, out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
