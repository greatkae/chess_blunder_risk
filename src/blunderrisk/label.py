"""Label each move as a blunder or not, using engine evaluations.

A move is a blunder when it lowers the mover's chance of winning by more than
a threshold (default: 20 percentage points).

Usage:
    python src/blunderrisk/label.py data/interim/<file>_sample.parquet [threshold]
"""
import sys
from pathlib import Path

import polars as pl

# Lichess's published curve for converting centipawns to win probability.
K = 0.00368208
DEFAULT_THRESHOLD = 0.20


def win_prob(cp):
    """Win probability (0 to 1) for the side whose evaluation is `cp` centipawns."""
    return 1.0 / (1.0 + (-K * cp).exp())


def label_moves(df, threshold=DEFAULT_THRESHOLD):
    """Add win-probability columns and an `is_blunder` flag to a move table.

    Needs columns: game_id, ply, mover, eval_cp_white (evaluation AFTER the move,
    from White's point of view). The evaluation BEFORE a move is the previous
    row's evaluation in the same game, so the first move of a game stays unlabeled.
    """
    df = df.sort(["game_id", "ply"])
    cp_after = pl.col("eval_cp_white").cast(pl.Float64)
    cp_before = cp_after.shift(1).over("game_id")
    side = pl.when(pl.col("mover") == "white").then(1.0).otherwise(-1.0)

    df = df.with_columns(
        win_prob(side * cp_before).alias("wp_before"),
        win_prob(side * cp_after).alias("wp_after"),
    ).with_columns((pl.col("wp_before") - pl.col("wp_after")).alias("wp_drop"))

    return df.with_columns(
        pl.when(pl.col("wp_drop").is_null())
        .then(None)
        .otherwise(pl.col("wp_drop") > threshold)
        .alias("is_blunder")
    )


def main(path, threshold=DEFAULT_THRESHOLD):
    df = label_moves(pl.read_parquet(path), threshold)
    out = Path("data/processed") / (Path(path).name.replace("_sample", "") .replace(".parquet", "") + "_labeled.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)

    labeled = df.filter(pl.col("is_blunder").is_not_null())
    n = labeled.height
    print(f"{df.height} moves, {n} labeled (the rest lack an evaluation before or after)")
    print(f"Blunder rate at {threshold:.0%} threshold: {labeled['is_blunder'].sum() / n:.2%}")
    print("Threshold sensitivity:")
    for t in (0.10, 0.15, 0.20, 0.30):
        rate = (labeled["wp_drop"] > t).sum() / n
        print(f"  drop > {t:.0%}: {rate:.2%} of moves")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_THRESHOLD)
