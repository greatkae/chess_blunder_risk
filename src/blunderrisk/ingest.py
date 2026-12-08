"""Randomly sample Lichess games that carry engine evaluations and clocks.

Usage:
    python src/blunderrisk/ingest.py data/raw/<file>.pgn.zst [max_games]
"""
import io
import random
import sys
from pathlib import Path

import chess.pgn
import polars as pl
import zstandard


def iter_game_texts(path):
    """Stream raw game text from a .pgn.zst file without parsing it.

    A game starts at a line beginning with '[Event '. Splitting on text is far
    faster than parsing every game, and only games that pass a cheap filter
    get parsed later.
    """
    with open(path, "rb") as fh:
        reader = zstandard.ZstdDecompressor().stream_reader(fh)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        buf = []
        for line in text:
            if line.startswith("[Event ") and buf:
                yield "".join(buf)
                buf = []
            buf.append(line)
        if buf:
            yield "".join(buf)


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


def main(path, max_games=1000, seed=42):
    """Uniform random sample of evaluated games across the WHOLE file.

    Uses reservoir sampling: every evaluated game in the file has the same
    chance of ending up in the sample, however large the file is.
    """
    rng = random.Random(seed)
    reservoir, seen, scanned = [], 0, 0
    for text in iter_game_texts(path):
        scanned += 1
        if "[%eval" in text:
            seen += 1
            if len(reservoir) < max_games:
                reservoir.append(text)
            else:
                j = rng.randrange(seen)
                if j < max_games:
                    reservoir[j] = text
        if scanned % 250000 == 0:
            print(f"scanned {scanned} games, {seen} with evals", flush=True)

    all_rows, kept = [], 0
    for text in reservoir:
        game = chess.pgn.read_game(io.StringIO(text))
        rows = move_rows(game) if game else []
        if rows:
            all_rows.extend(rows)
            kept += 1

    out = Path("data/interim") / (Path(path).name.split(".")[0] + "_sample.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(all_rows, infer_schema_length=None)
    df.write_parquet(out)
    print(f"scanned {scanned} games, {seen} had evals, sampled {kept}, "
          f"{df.height} moves -> {out}")
    print(df.head())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
