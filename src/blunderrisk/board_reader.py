"""Read a chess position from a board screenshot.

The picture is cut into 64 squares. A small classifier labels each square as one of
12 pieces or empty. The classifier is trained on many piece styles and board colors
(see scripts/train_board_classifier.py).

The image must show the board only (use the trim sliders in the app to remove margins).
"""
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

LABELS = ["empty", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]   # FEN letters
SIDE = 20                                                                          # pixels per square after resizing
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "board_classifier.joblib"


def square_features(sq):
    """Features for one square image.

    Two views of the same square: the picture minus its own background color (removes the board theme, so
    one classifier works on brown, green or blue boards) and the absolute brightness (tells a white piece
    from a black one). The background color itself is added at the end.
    """
    raw = np.asarray(sq.convert("RGB").resize((SIDE * 2, SIDE * 2), Image.LANCZOS), dtype=np.float32)
    border = np.concatenate([raw[:3].reshape(-1, 3), raw[-3:].reshape(-1, 3),
                             raw[:, :3].reshape(-1, 3), raw[:, -3:].reshape(-1, 3)])
    diff = (raw - np.median(border, axis=0)).reshape(SIDE, 2, SIDE, 2, 3).mean(axis=(1, 3)) / 255.0
    gray = raw.mean(axis=2).reshape(SIDE, 2, SIDE, 2).mean(axis=(1, 3)) / 255.0     # absolute brightness
    return np.concatenate([diff.ravel(), gray.ravel(), np.median(border, axis=0) / 255.0])


def split_squares(board_img):
    """Cut a board-only image into an 8x8 grid. Returns rows from the top of the picture, left to right."""
    img = board_img.convert("RGB")
    w, h = img.size
    return [[img.crop((round(c * w / 8), round(r * h / 8), round((c + 1) * w / 8), round((r + 1) * h / 8)))
             for c in range(8)] for r in range(8)]


def load_classifier():
    return joblib.load(MODEL_PATH)


def _probabilities(img, box, model):
    squares = split_squares(img.crop(box))
    feats = np.array([square_features(sq) for row in squares for sq in row])
    return model.predict_proba(feats)


def refine_box(img, box, model, max_shift=0.015, steps=3, passes=1):
    """Nudge each edge of `box` by up to `max_shift` of the board size and keep what the classifier is most sure of.

    A box that is off by a few percent leaks neighboring squares into every square. A correct grid makes
    the classifier confident on all 64 squares, so confidence is a good signal for the right alignment.
    """
    left, top, right, bottom = [float(v) for v in box]
    best = _probabilities(img, tuple(round(v) for v in (left, top, right, bottom)), model).max(axis=1).mean()
    offsets = np.linspace(-max_shift, max_shift, steps)
    for _ in range(passes):
        for side in range(4):
            for off in offsets:
                size = right - left if side in (0, 2) else bottom - top
                trial = [left, top, right, bottom]
                trial[side] += off * size
                if trial[0] < 0 or trial[1] < 0 or trial[2] > img.width or trial[3] > img.height:
                    continue
                if trial[2] - trial[0] < 64 or trial[3] - trial[1] < 64:
                    continue
                score = _probabilities(img, tuple(round(v) for v in trial), model).max(axis=1).mean()
                if score > best + 1e-4:
                    best, (left, top, right, bottom) = score, trial
    return tuple(round(v) for v in (left, top, right, bottom))


def read_board(img, box=None, model=None, black_at_bottom=False, refine=True):
    """Read a board from a screenshot.

    `box` = (left, top, right, bottom) in pixels around the board; the whole image if omitted.
    Returns (placement, confidence, box): the FEN piece-placement field, 64 confidences (rank 8 to rank 1,
    file a to h), and the box actually used after alignment.
    """
    model = model or load_classifier()
    img = img.convert("RGB")
    box = tuple(box) if box else (0, 0, img.width, img.height)
    if refine:
        box = refine_box(img, box, model)
    proba = _probabilities(img, box, model)
    grid = np.array([LABELS[i] for i in proba.argmax(axis=1)]).reshape(8, 8)
    conf = proba.max(axis=1).reshape(8, 8)
    if black_at_bottom:                       # the picture is rotated 180 degrees
        grid, conf = grid[::-1, ::-1], conf[::-1, ::-1]
    ranks = []
    for r in range(8):
        out, empty = "", 0
        for c in range(8):
            if grid[r, c] == "empty":
                empty += 1
            else:
                out += (str(empty) if empty else "") + grid[r, c]
                empty = 0
        ranks.append(out + (str(empty) if empty else ""))
    return "/".join(ranks), conf.ravel().tolist(), box


def make_fen(placement, white_to_move=True, fullmove=1):
    """Complete FEN. Castling rights and en passant are unknown from a picture, so they are left out."""
    return f"{placement} {'w' if white_to_move else 'b'} - - 0 {fullmove}"
