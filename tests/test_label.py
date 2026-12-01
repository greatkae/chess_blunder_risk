import polars as pl
import pytest

from blunderrisk.label import label_moves, win_prob


def make(rows):
    """rows: list of (mover, eval_cp_white) in ply order, for one game."""
    return pl.DataFrame(
        {
            "game_id": ["g1"] * len(rows),
            "ply": list(range(1, len(rows) + 1)),
            "mover": [r[0] for r in rows],
            "eval_cp_white": [r[1] for r in rows],
        }
    )


def blunders(rows, **kw):
    return label_moves(make(rows), **kw)["is_blunder"].to_list()


def test_equal_position_is_fifty_percent():
    assert pl.DataFrame({"cp": [0.0]}).select(win_prob(pl.col("cp")))[0, 0] == pytest.approx(0.5)


def test_win_probability_is_symmetric():
    df = pl.DataFrame({"cp": [250.0]}).select(
        win_prob(pl.col("cp")).alias("a"), win_prob(-pl.col("cp")).alias("b")
    )
    assert df[0, "a"] + df[0, "b"] == pytest.approx(1.0)


def test_first_move_is_unlabeled():
    assert blunders([("white", 20), ("black", 10)])[0] is None


def test_white_blunder_when_eval_collapses():
    # White is +3.00, then plays a move that leaves the game at -3.00.
    assert blunders([("black", 300), ("white", -300)])[1] is True


def test_quiet_move_is_not_a_blunder():
    assert blunders([("black", 30), ("white", 20)])[1] is False


def test_black_perspective_is_flipped():
    # Eval is from White's side: black was at -1.00 (good for black), then the
    # eval jumps to +4.00 (good for white), so black blundered.
    assert blunders([("white", -100), ("black", 400)])[1] is True


def test_gaining_advantage_is_not_a_blunder():
    # White improves from 0 to +3.00.
    assert blunders([("black", 0), ("white", 300)])[1] is False


def test_missing_eval_gives_no_label():
    assert blunders([("white", 20), ("black", None), ("white", 15)]) == [None, None, None]


def test_threshold_changes_the_label():
    rows = [("black", 0), ("white", -150)]
    assert blunders(rows, threshold=0.10)[1] is True
    assert blunders(rows, threshold=0.30)[1] is False
