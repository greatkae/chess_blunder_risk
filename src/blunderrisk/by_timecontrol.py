"""Blunder rate by clock time, split by time control (bullet, blitz, rapid, classical).

Usage:
    python src/blunderrisk/by_timecontrol.py data/processed/<file>_labeled.parquet
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from blunderrisk.explore import BLUE, GRID, INK, LABELS, MUTED, rate_by_clock

ORDER = ["Bullet", "Blitz", "Rapid", "Classical"]
MIN_MOVES = 5000   # skip a time control with fewer moves than this
MIN_BUCKET = 500   # leave a bar out when its bucket has fewer moves than this


def category(col="time_control"):
    """Lichess rule: estimated game length = base seconds + 40 * increment."""
    base = pl.col(col).str.extract(r"^(\d+)", 1).cast(pl.Float64, strict=False)
    inc = pl.col(col).str.extract(r"\+(\d+)$", 1).cast(pl.Float64, strict=False).fill_null(0)
    est = base + 40 * inc
    return (
        pl.when(est.is_null()).then(None)
        .when(est < 180).then(pl.lit("Bullet"))
        .when(est < 480).then(pl.lit("Blitz"))
        .when(est < 1500).then(pl.lit("Rapid"))
        .otherwise(pl.lit("Classical"))
    )


def stats_by_category(df):
    df = df.with_columns(category().alias("tc_cat")).filter(pl.col("tc_cat").is_not_null())
    out = {}
    for name in ORDER:
        sub = df.filter(pl.col("tc_cat") == name)
        if sub.height >= MIN_MOVES:
            out[name] = rate_by_clock(sub)
    return out


def plot(stats, out_path):
    names = list(stats)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.4), dpi=160,
                             sharey=True, squeeze=False)
    top = 0
    for ax, name in zip(axes[0], names):
        s = stats[name].filter(pl.col("n") >= MIN_BUCKET)
        idx, rates = s["idx"].to_list(), (s["rate"] * 100).to_list()
        errs, ns = (s["se"] * 100 * 1.96).to_list(), s["n"].to_list()
        ax.bar(idx, rates, width=0.65, color=BLUE, yerr=errs,
               error_kw={"ecolor": MUTED, "elinewidth": 1.0, "capsize": 2})
        for i, r, e in zip(idx, rates, errs):
            ax.text(i, r + e + 0.2, f"{r:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        top = max([top] + [r + e for r, e in zip(rates, errs)])
        ax.set_xticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, fontsize=7.5, color=MUTED, rotation=45, ha="right")
        ax.set_title(f"{name}  ({sum(ns):,} moves)", loc="left", color=INK,
                     fontsize=11, fontweight="bold")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", colors=MUTED, labelsize=8, length=0)
        ax.tick_params(axis="x", length=0)
    axes[0][0].set_ylabel("Moves that are blunders (%)", color=MUTED, fontsize=9.5)
    axes[0][0].set_ylim(0, top * 1.15)
    fig.suptitle("Blunder rate by time left on the clock, split by time control",
                 x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.01, "Time left after the move. Whiskers show 95% confidence intervals. "
             f"Buckets under {MIN_BUCKET} moves are left out.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")


def main(path):
    df = pl.read_parquet(path)
    stats = stats_by_category(df)
    for name, s in stats.items():
        print(f"\n{name}")
        print(s.select("bucket", "n", (pl.col("rate") * 100).round(2).alias("blunder_%")))
    out = "reports/blunder_by_clock_timecontrol.png"
    plot(stats, out)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
