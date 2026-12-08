"""Validation checks for the blunder-risk model.

1. Time-control transfer: train on blitz games, test on held-out blitz games, then on
   rapid and bullet games the model never saw.
2. Balanced positions: repeat the comparison using only positions where the player
   to move is neither clearly winning nor clearly losing, so the label cannot
   depend on how lopsided the position already is.

Usage:
    python src/blunderrisk/validate.py data/processed/<x>_labeled.parquet data/processed/<x>_features.parquet
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from blunderrisk.explore import BLUE, GRID, INK, MUTED
from blunderrisk.train import (DIFFICULTY, LIGHT_BLUE, RATING, SEED, build_table, fit_lgbm,
                               fit_logistic, score, split_games)

CLOCK_CONT = ["clock_before", "clock_frac"]   # no time-control dummies: they are constant within one group
SETS = {
    "Rating only": RATING,
    "Rating + difficulty": RATING + DIFFICULTY,
    "Rating + difficulty + clock": RATING + DIFFICULTY + CLOCK_CONT,
}
SHADES = ["#c9dcf5", LIGHT_BLUE, BLUE]
BALANCED = (0.20, 0.80)
MIN_MOVES = 3000


def arrays(d, cols):
    return d.select(cols).to_numpy().astype(float), d["y"].to_numpy(), d["game_id"].to_numpy()


def fit_and_score(train, test, cols, label):
    """Fit both algorithms on `train`, score on `test`."""
    Xtr, ytr, gtr = arrays(train, cols)
    Xte, yte, _ = arrays(test, cols)
    models = {"Logistic regression": fit_logistic(Xtr, ytr), "LightGBM": fit_lgbm(Xtr, ytr, gtr)}
    rows = []
    for algo, m in models.items():
        p = m.predict_proba(Xte)[:, 1]
        s = score(yte, p)
        base = yte.mean()
        rows.append({"test": label, "algorithm": algo, "n_moves": len(yte),
                     "base_rate": round(base, 4), "mean_predicted": round(p.mean(), 4),
                     "pr_auc": round(s["pr_auc"], 4), "lift": round(s["pr_auc"] / base, 2),
                     "roc_auc": round(s["roc_auc"], 4), "log_loss": round(s["log_loss"], 4)})
    return rows


def time_control_transfer(df):
    blitz = df.filter(pl.col("tc") == "Blitz")
    tr_idx, te_idx = split_games(blitz["game_id"].to_numpy(), 0.20, SEED)
    train, held = blitz[tr_idx], blitz[te_idx]
    targets = [("Blitz held-out", held)]
    for name in ("Rapid", "Bullet"):
        sub = df.filter(pl.col("tc") == name)
        if sub.height >= MIN_MOVES:
            targets.append((f"{name} unseen", sub))
    rows = []
    for fs_name, cols in SETS.items():
        for label, test in targets:
            for r in fit_and_score(train, test, cols, label):
                rows.append({"features": fs_name, **r})
        print(f"done: {fs_name}", flush=True)
    return pl.DataFrame(rows), train.height


def balanced_positions(df):
    lo, hi = BALANCED
    sub = df.filter((pl.col("best_wp") >= lo) & (pl.col("best_wp") <= hi))
    tr_idx, te_idx = split_games(sub["game_id"].to_numpy(), 0.20, SEED)
    train, test = sub[tr_idx], sub[te_idx]
    rows = []
    for fs_name, cols in SETS.items():
        for r in fit_and_score(train, test, cols, "Balanced positions"):
            rows.append({"features": fs_name, **r})
    return pl.DataFrame(rows), sub.height


def plot_transfer(t, out):
    t = t.filter(pl.col("algorithm") == "LightGBM")
    tests = t["test"].unique(maintain_order=True).to_list()
    x = np.arange(len(tests))
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    top = 0
    for k, (fs, color) in enumerate(zip(SETS, SHADES)):
        vals = [t.filter((pl.col("features") == fs) & (pl.col("test") == s))["lift"][0] for s in tests]
        bars = ax.bar(x + (k - 1) * 0.26, vals, 0.25, color=color, label=fs)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f}x", ha="center", fontsize=8, color=INK)
        top = max(top, max(vals))
    ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(tests, fontsize=9, color=MUTED)
    ax.set_ylim(0, top * 1.3)
    ax.set_ylabel("PR-AUC as a multiple of random guessing", color=MUTED, fontsize=9.5)
    ax.set_title("Trained on blitz games, tested on other time controls", loc="left",
                 color=INK, fontsize=13, fontweight="bold", pad=12)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=1)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")


def show(table, cols):
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_rows=40, tbl_cols=-1,
                   tbl_width_chars=110, fmt_str_lengths=40, tbl_hide_dataframe_shape=True,
                   tbl_hide_column_data_types=True):
        print(table.select(cols))


def main(labeled_path, features_path):
    df = build_table(labeled_path, features_path)
    print(f"{df.height} moves, {df['game_id'].n_unique()} games")
    print(df.group_by("tc").agg(pl.len().alias("moves")).sort("moves", descending=True))

    Path("reports").mkdir(exist_ok=True)
    t, n_train = time_control_transfer(df)
    t.write_csv("reports/validation_timecontrol.csv")
    plot_transfer(t, "reports/validation_timecontrol.png")
    print(f"\n1. TIME-CONTROL TRANSFER (trained on {n_train} blitz moves)")
    show(t.filter(pl.col("algorithm") == "LightGBM"), ["features", "test", "n_moves", "base_rate", "mean_predicted", "pr_auc", "lift"])

    b, n_bal = balanced_positions(df)
    b.write_csv("reports/validation_balanced.csv")
    print(f"\n2. BALANCED POSITIONS ONLY (best_wp between {BALANCED[0]} and {BALANCED[1]}; {n_bal} moves)")
    show(b, ["features", "algorithm", "pr_auc", "lift", "roc_auc", "log_loss"])
    print("\nsaved -> reports/validation_timecontrol.png, validation_timecontrol.csv, validation_balanced.csv")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
