"""Read a sample of Lichess games that carry engine evaluations and clocks.

Usage:
    python src/blunderrisk/ingest.py data/raw/<file>.pgn.zst [max_games]
"""
import io
import sys
from pathlib import Path

import chess.pgn
import polars as pl
import zstandard


def iter_games(path):
    """Stream games from a .pgn.zst file without unpacking it to disk."""
    with open(path, "rb") as fh:
        reader = zstandard.ZstdDecompressor().stream_reader(fh)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        while True:
            game = chess.pgn.read_game(text)
            if game is None:
                return
            yield game


def to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def move_rows(game):
    """One row per move; returns [] if the game has no engine evaluations."""
    h = game.headers
    game_id = h.get("Site", "").rsplit("/", 1)[-1]
    rows, has_eval = [], False
    node, ply = game, 0
    while node.variations:
        node = node.variation(0)
        ply += 1
        score = node.eval()
        if score is not None:
            has_eval = True
        rows.append({
            "game_id": game_id,
            "ply": ply,
            "mover": "white" if ply % 2 == 1 else "black",
            "move_uci": node.move.uci(),
            "eval_cp_white": score.white().score(mate_score=10000) if score else None,
            "clock_sec": node.clock(),
            "white_elo": to_int(h.get("WhiteElo")),
            "black_elo": to_int(h.get("BlackElo")),
            "time_control": h.get("TimeControl"),
            "event": h.get("Event"),
        })
    return rows if has_eval else []


def main(path, max_games=1000):
    all_rows, kept, scanned = [], 0, 0
    for game in iter_games(path):
        scanned += 1
        rows = move_rows(game)
        if rows:
            all_rows.extend(rows)
            kept += 1
        if scanned % 5000 == 0:
            print(f"scanned {scanned} games, kept {kept}", flush=True)
        if kept >= max_games:
            break
    out = Path("data/interim") / (Path(path).name.split(".")[0] + "_sample.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(all_rows, infer_schema_length=None)
    df.write_parquet(out)
    print(f"scanned {scanned} games, kept {kept} with evals, {df.height} moves -> {out}")
    print(df.head())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
