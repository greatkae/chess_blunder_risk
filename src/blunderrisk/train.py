"""Train and compare blunder-risk models.

Four feature sets (rating only, + clock, + difficulty, + difficulty + clock) are fit
with two algorithms (logistic regression and LightGBM). Games, not moves, are split
into train and test, because moves inside one game are correlated.

Usage:
    python src/blunderrisk/train.py data/processed/<x>_labeled.parquet data/processed/<x>_features.parquet
"""
import sys
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from blunderrisk.by_timecontrol import category
from blunderrisk.explore import BLUE, GRID, INK, MUTED

warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", message=".*TreeExplainer.*")
warnings.filterwarnings("ignore", message=".*valid feature names.*")

LIGHT_BLUE = "#8fb8ec"
SEED = 42

RATING = ["mover_elo", "opp_elo"]
DIFFICULTY = ["n_legal", "gap_best_second", "n_good_moves", "wp_range_top5", "best_wp",
              "n_pieces", "material_balance", "in_check_int", "ply"]
CLOCK = ["clock_before", "clock_frac", "is_bullet", "is_blitz", "is_rapid"]
FEATURE_SETS = {
    "Rating only": RATING,
    "Rating + clock": RATING + CLOCK,
    "Rating + difficulty": RATING + DIFFICULTY,
    "Rating + difficulty + clock": RATING + DIFFICULTY + CLOCK,
}


def build_table(labeled_path, features_path):
    """One row per labeled move: every feature is known BEFORE the player moves.

    The clock in the data is the time left AFTER a move, which already reflects how
    long the player thought. So the clock feature is the player's previous reading
    (their time before this move; the starting time on their first move).
    """
    cols = ["game_id", "ply", "mover", "white_elo", "black_elo", "clock_sec",
            "time_control", "is_blunder"]
    lab = pl.read_parquet(labeled_path, columns=cols).sort(["game_id", "ply"])
    base = pl.col("time_control").str.extract(r"^(\d+)", 1).cast(pl.Float64, strict=False)
    inc = pl.col("time_control").str.extract(r"\+(\d+)$", 1).cast(pl.Float64, strict=False).fill_null(0)
    lab = lab.with_columns(base.alias("base_sec"), (base + 40 * inc).alias("est_sec"), category().alias("tc"),
                           pl.col("clock_sec").cast(pl.Float64).shift(2).over("game_id").alias("clock_prev"))
    lab = lab.with_columns(
        pl.when(pl.col("ply") <= 2).then(pl.col("base_sec")).otherwise(pl.col("clock_prev")).alias("clock_before"),
        pl.when(pl.col("mover") == "white").then(pl.col("white_elo")).otherwise(pl.col("black_elo")).alias("mover_elo"),
        pl.when(pl.col("mover") == "white").then(pl.col("black_elo")).otherwise(pl.col("white_elo")).alias("opp_elo"),
    ).with_columns(
        (pl.col("clock_before") / pl.col("est_sec")).alias("clock_frac"),
        (pl.col("tc") == "Bullet").cast(pl.Int8).alias("is_bullet"),
        (pl.col("tc") == "Blitz").cast(pl.Int8).alias("is_blitz"),
        (pl.col("tc") == "Rapid").cast(pl.Int8).alias("is_rapid"),
    )
    feats = pl.read_parquet(features_path).with_columns(pl.col("in_check").cast(pl.Int8).alias("in_check_int"))
    df = lab.join(feats, on=["game_id", "ply"], how="inner")
    needed = sorted(set(RATING + DIFFICULTY + CLOCK))
    df = df.filter(pl.col("is_blunder").is_not_null()).drop_nulls(needed)
    finite = pl.all_horizontal([pl.col(c).cast(pl.Float64).is_finite() for c in needed])
    df = df.filter(finite)
    return df.with_columns(pl.col("is_blunder").cast(pl.Int8).alias("y"))


def split_games(groups, test_size, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(np.zeros(len(groups)), groups=groups))


def fit_logistic(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)


def fit_lgbm(X, y, groups):
    tr, va = split_games(groups, 0.15, SEED)
    model = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=31,
                               min_child_samples=100, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=SEED, verbose=-1)
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


def score(y, p):
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p)}


def plot_comparison(results, base_rate, out):
    names = list(FEATURE_SETS)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    for k, (algo, color) in enumerate([("Logistic regression", LIGHT_BLUE), ("LightGBM", BLUE)]):
        vals = [results[(n, algo)]["pr_auc"] for n in names]
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, color=color, label=algo)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    ax.axhline(base_rate, color=MUTED, linewidth=1, linestyle="--", label=f"Random guessing ({base_rate:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" + ", "\n+ ") for n in names], fontsize=9, color=MUTED)
    ax.set_ylabel("PR-AUC on held-out games (higher is better)", color=MUTED, fontsize=9.5)
    ax.set_title("What each group of features adds", loc="left", color=INK, fontsize=13, fontweight="bold", pad=12)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0)
    top = max(r["pr_auc"] for r in results.values())
    ax.set_ylim(0, top * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")


def plot_calibration(y, preds, out, bins=10):
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=160)
    top = 0
    for (label, p), color in zip(preds.items(), [LIGHT_BLUE, BLUE]):
        edges = np.quantile(p, np.linspace(0, 1, bins + 1))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
        xs = np.array([p[idx == b].mean() for b in range(bins)]) * 100
        ys = np.array([y[idx == b].mean() for b in range(bins)]) * 100
        ax.plot(xs, ys, marker="o", color=color, label=label, linewidth=1.8)
        top = max(top, xs.max(), ys.max())
    ax.plot([0, top * 1.05], [0, top * 1.05], color=MUTED, linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted blunder probability (%)", color=MUTED, fontsize=9.5)
    ax.set_ylabel("Actual blunder rate (%)", color=MUTED, fontsize=9.5)
    ax.set_title("Calibration on held-out games", loc="left", color=INK, fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, facecolor="white")


def plot_shap(model, X, names, out, n=5000):
    import shap
    rng = np.random.default_rng(SEED)
    sample = X[rng.choice(len(X), size=min(n, len(X)), replace=False)]
    values = shap.TreeExplainer(model).shap_values(sample)
    if isinstance(values, list):
        values = values[1]
    imp = np.abs(values).mean(axis=0)
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=160)
    ax.barh([names[i] for i in order], imp[order], color=BLUE, height=0.65)
    ax.set_xlabel("Average impact on predicted blunder risk (SHAP, log-odds)", color=MUTED, fontsize=9.5)
    ax.set_title("What drives the predictions", loc="left", color=INK, fontsize=13, fontweight="bold", pad=12)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")


def main(labeled_path, features_path):
    df = build_table(labeled_path, features_path)
    y = df["y"].to_numpy()
    groups = df["game_id"].to_numpy()
    print(f"{df.height} moves from {df['game_id'].n_unique()} games, blunder rate {y.mean():.2%}")

    train_idx, test_idx = split_games(groups, 0.20, SEED)
    print(f"train: {len(train_idx)} moves, test: {len(test_idx)} moves (games never shared)\n")
    results, models, preds = {}, {}, {}
    for name, cols in FEATURE_SETS.items():
        X = df.select(cols).to_numpy().astype(float)
        lr = fit_logistic(X[train_idx], y[train_idx])
        gb = fit_lgbm(X[train_idx], y[train_idx], groups[train_idx])
        for algo, m in [("Logistic regression", lr), ("LightGBM", gb)]:
            p = m.predict_proba(X[test_idx])[:, 1]
            results[(name, algo)] = score(y[test_idx], p)
            models[(name, algo)] = m
            preds[(name, algo)] = p
        print(f"fit: {name}", flush=True)

    base = y[test_idx].mean()
    print(f"\nTest blunder rate (what random guessing scores on PR-AUC): {base:.4f}")
    rows = [{"features": n, "model": a, **{k: round(v, 4) for k, v in r.items()}}
            for (n, a), r in results.items()]
    table = pl.DataFrame(rows)
    print(table)
    Path("reports").mkdir(exist_ok=True)
    table.write_csv("reports/model_results.csv")

    full = "Rating + difficulty + clock"
    plot_comparison(results, base, "reports/model_comparison.png")
    plot_calibration(y[test_idx], {a: preds[(full, a)] for a in ("Logistic regression", "LightGBM")},
                     "reports/calibration.png")
    print("saved -> reports/model_comparison.png, reports/calibration.png, reports/model_results.csv")

    lr_full = models[(full, "Logistic regression")]
    coefs = lr_full[-1].coef_[0]
    print("\nLogistic regression, odds ratio per 1 standard deviation increase:")
    for c, v in sorted(zip(FEATURE_SETS[full], np.exp(coefs)), key=lambda t: -abs(np.log(t[1]))):
        print(f"  {c:18s} {v:6.3f}")

    Xf = df.select(FEATURE_SETS[full]).to_numpy().astype(float)
    try:
        plot_shap(models[(full, "LightGBM")], Xf[test_idx], FEATURE_SETS[full], "reports/shap_importance.png")
        print("saved -> reports/shap_importance.png")
    except Exception as exc:
        print(f"SHAP chart skipped: {exc}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": models[(full, "LightGBM")], "features": FEATURE_SETS[full]}, "models/blunder_lgbm.joblib")
    print("saved -> models/blunder_lgbm.joblib")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
