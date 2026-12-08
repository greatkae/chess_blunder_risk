"""Position-difficulty features from Stockfish.

For every labeled move, replay the game to the position BEFORE the move and ask
Stockfish for its top 5 moves. Features describe how hard the position is for
the player to move. Nothing here uses the move that was actually played, so
the features are known before the player decides.

Usage:
    python src/blunderrisk/features.py data/processed/<file>_labeled.parquet [n_games] [depth] [workers]

Try a small run first (for example 50 games) to measure the speed.
"""
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import chess
import chess.engine
import polars as pl

from blunderrisk.label import K

MULTIPV = 5          # how many of Stockfish's best moves to look at
GOOD_MARGIN = 0.10   # a move is "good" if within 10 win-probability points of the best
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

ENGINE = None
DEPTH = 10


def win_prob(cp):
    return 1.0 / (1.0 + math.exp(-K * cp))


def init_worker(depth):
    """Start one Stockfish per worker process."""
    global ENGINE, DEPTH
    DEPTH = depth
    path = shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else "stockfish")
    ENGINE = chess.engine.SimpleEngine.popen_uci(path)
    ENGINE.configure({"Threads": 1, "Hash": 64})


def material_balance(board, side):
    """Material (pawn units) of `side` minus the opponent's."""
    total = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUE.get(piece.piece_type, 0)
        total += value if piece.color == side else -value
    return total


def position_features(board, fresh=False):
    """Difficulty features for the player to move in `board`.

    fresh=True clears the engine's memory first, so the same position always gives
    the same answer (the app uses this; the training run does not need it)."""
    side = board.turn
    n_legal = board.legal_moves.count()
    row = {
        "n_legal": n_legal,
        "in_check": board.is_check(),
        "n_pieces": len(board.piece_map()),
        "material_balance": material_balance(board, side),
    }
    infos = ENGINE.analyse(board, chess.engine.Limit(depth=DEPTH), multipv=min(MULTIPV, n_legal),
                           game=object() if fresh else None)
    cps = [i["score"].pov(side).score(mate_score=10000) for i in infos]
    wps = [win_prob(c) for c in cps]
    row["best_cp"] = cps[0]
    row["best_wp"] = wps[0]
    row["gap_best_second"] = wps[0] - wps[1] if len(wps) > 1 else 1.0  # forced move: gap is maximal
    row["n_good_moves"] = sum(w >= wps[0] - GOOD_MARGIN for w in wps)
    row["wp_range_top5"] = wps[0] - wps[-1]
    return row


def process_game(task):
    """Replay one game and compute features for each labeled move."""
    game_id, moves = task          # moves: list of (ply, move_uci, is_labeled)
    board, rows = chess.Board(), []
    for ply, uci, labeled in moves:
        if labeled:
            feats = position_features(board)
            feats.update({"game_id": game_id, "ply": ply})
            rows.append(feats)
        try:
            board.push_uci(uci)
        except ValueError:         # unexpected move (for example a variant): stop this game
            break
    return rows


def build_tasks(df, n_games, seed=42):
    ids = df["game_id"].unique().sort().to_list()
    if n_games < len(ids):
        import random
        ids = random.Random(seed).sample(ids, n_games)
    df = df.filter(pl.col("game_id").is_in(ids)).sort(["game_id", "ply"])
    tasks = []
    for part in df.partition_by("game_id", maintain_order=True):
        moves = list(zip(part["ply"].to_list(), part["move_uci"].to_list(),
                         part["is_blunder"].is_not_null().to_list()))
        tasks.append((part["game_id"][0], moves))
    return tasks


def main(path, n_games=2000, depth=10, workers=None):
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    df = pl.read_parquet(path, columns=["game_id", "ply", "move_uci", "is_blunder"])
    tasks = build_tasks(df, n_games)
    n_pos = sum(sum(1 for m in t[1] if m[2]) for t in tasks)
    print(f"{len(tasks)} games, {n_pos} positions, depth {depth}, {workers} workers", flush=True)

    rows, start = [], time.time()
    with mp.Pool(workers, initializer=init_worker, initargs=(depth,)) as pool:
        for i, game_rows in enumerate(pool.imap_unordered(process_game, tasks, chunksize=4), 1):
            rows.extend(game_rows)
            if i % 100 == 0 or i == len(tasks):
                elapsed = time.time() - start
                eta = elapsed / i * (len(tasks) - i)
                print(f"{i}/{len(tasks)} games, {len(rows)} positions, "
                      f"{elapsed / 60:.1f} min elapsed, about {eta / 60:.1f} min left", flush=True)

    out = Path("data/processed") / (Path(path).name.replace("_labeled", "").replace(".parquet", "") + "_features.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    feats = pl.DataFrame(rows, infer_schema_length=None).sort(["game_id", "ply"])
    feats.write_parquet(out)
    print(feats.select(pl.col(pl.Float64, pl.Int64).mean()).transpose(include_header=True,
          column_names=["mean"]))
    print(f"saved -> {out}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 2000, int(a[3]) if len(a) > 3 else 10,
         int(a[4]) if len(a) > 4 else None)
