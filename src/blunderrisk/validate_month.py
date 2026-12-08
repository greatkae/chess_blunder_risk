"""Later-month validation: train on one month, test on a different, later month.

The model trains on 80% of the games from the first month. It is scored on the
other 20% of those games (same month) and on every game from the later month.

Usage:
    python src/blunderrisk/validate_month.py \
        data/processed/<month1>_labeled.parquet data/processed/<month1>_features.parquet \
        data/processed/<month2>_labeled.parquet data/processed/<month2>_features.parquet
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from blunderrisk.explore import BLUE, GRID, INK, MUTED
from blunderrisk.train import (FEATURE_SETS, LIGHT_BLUE, SEED, build_table, fit_lgbm, fit_logistic,
                               plot_calibration, score, split_games)

SHADES = ["#d7e5f8", "#b4cff2", LIGHT_BLUE, BLUE]


def month_label(path):
    """'lichess_db_standard_rated_2018-05_labeled.parquet' -> '2018-05'."""
    for part in Path(path).name.split("_"):
        if len(part) == 7 and part[4] == "-" and part[:4].isdigit():
            return part
    return Path(path).stem


def plot_lift(table, tests, out):
    t = table.filter(pl.col("algorithm") == "LightGBM")
    x = np.arange(len(tests))
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    top = 0
    for k, (fs, color) in enumerate(zip(FEATURE_SETS, SHADES)):
        vals = [t.filter((pl.col("features") == fs) & (pl.col("test") == s))["lift"][0] for s in tests]
        bars = ax.bar(x + (k - 1.5) * 0.2, vals, 0.19, color=color, label=fs)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f}x", ha="center", fontsize=8, color=INK)
        top = max(top, max(vals))
    ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(tests, fontsize=9.5, color=MUTED)
    ax.set_ylim(0, top * 1.35)
    ax.set_ylabel("PR-AUC as a multiple of random guessing", color=MUTED, fontsize=9.5)
    ax.set_title("Trained on one month, tested on a later month", loc="left", color=INK,
                 fontsize=13, fontweight="bold", pad=12)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, facecolor="white")


def main(lab1, feat1, lab2, feat2):
    m1, m2 = month_label(lab1), month_label(lab2)
    d1, d2 = build_table(lab1, feat1), build_table(lab2, feat2)
    print(f"{m1}: {d1.height} moves, {d1['game_id'].n_unique()} games, blunder rate {d1['y'].mean():.2%}")
    print(f"{m2}: {d2.height} moves, {d2['game_id'].n_unique()} games, blunder rate {d2['y'].mean():.2%}\n")

    tr_idx, te_idx = split_games(d1["game_id"].to_numpy(), 0.20, SEED)
    train, held = d1[tr_idx], d1[te_idx]
    tests = {f"{m1} held-out games": held, f"{m2} (later month)": d2}

    rows, preds = [], {}
    for fs_name, cols in FEATURE_SETS.items():
        Xtr = train.select(cols).to_numpy().astype(float)
        ytr, gtr = train["y"].to_numpy(), train["game_id"].to_numpy()
        models = {"Logistic regression": fit_logistic(Xtr, ytr), "LightGBM": fit_lgbm(Xtr, ytr, gtr)}
        for label, d in tests.items():
            X, y = d.select(cols).to_numpy().astype(float), d["y"].to_numpy()
            for algo, m in models.items():
                p = m.predict_proba(X)[:, 1]
                s, base = score(y, p), y.mean()
                rows.append({"features": fs_name, "test": label, "algorithm": algo, "n_moves": len(y),
                             "base_rate": round(base, 4), "mean_predicted": round(p.mean(), 4),
                             "pr_auc": round(s["pr_auc"], 4), "lift": round(s["pr_auc"] / base, 2),
                             "roc_auc": round(s["roc_auc"], 4), "log_loss": round(s["log_loss"], 4)})
                if fs_name == "Rating + difficulty + clock" and algo == "LightGBM":
                    preds[label] = (p, y)
        print(f"done: {fs_name}", flush=True)

    table = pl.DataFrame(rows)
    Path("reports").mkdir(exist_ok=True)
    table.write_csv("reports/validation_month.csv")
    cols = ["features", "test", "n_moves", "base_rate", "mean_predicted", "pr_auc", "lift", "roc_auc"]
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_rows=40, tbl_cols=-1, tbl_width_chars=120,
                   fmt_str_lengths=40, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(table.filter(pl.col("algorithm") == "LightGBM").select(cols))

    plot_lift(table, list(tests), "reports/validation_month.png")
    (p_later, y_later) = preds[f"{m2} (later month)"]
    plot_calibration(y_later, {f"LightGBM on {m2}": p_later}, "reports/calibration_later_month.png")
    print("\nsaved -> reports/validation_month.png, calibration_later_month.png, validation_month.csv")


if __name__ == "__main__":
    main(*sys.argv[1:5])
