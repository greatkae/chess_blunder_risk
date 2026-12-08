"""Train the board-square classifier on rendered pieces from many piece styles.

Needs (not part of the app):
    pip install cairosvg
    git clone --depth 1 --filter=blob:none --sparse https://github.com/lichess-org/lila && \
        (cd lila && git sparse-checkout set public/piece)
Usage:
    python scripts/train_board_classifier.py path/to/lila/public/piece
Piece artwork is from the Lichess open-source repository (see its licenses); only the trained
classifier is kept in this project.
"""
import io
import random
import sys
from pathlib import Path

import cairosvg
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from sklearn.neural_network import MLPClassifier

from blunderrisk.board_reader import LABELS, square_features

SKIP = ["disguised"]   # every piece looks the same in this style, so it cannot teach anything
HOLDOUT = ["merida", "staunty", "pirouetti", "kosal", "chess7", "cardinal", "gioco", "caliente"]
THEMES = [("#f0d9b5", "#b58863"), ("#dee3e6", "#8ca2ad"), ("#ffffdd", "#86a666"), ("#eeeed2", "#769656"),
          ("#e8e8e8", "#a0a0a0"), ("#f3e5c8", "#c19a6b"), ("#ececec", "#7b61a3"), ("#fce4ec", "#ad6c80"),
          ("#e0e0e0", "#4a6572"), ("#f7f1e3", "#8b5a2b"), ("#ebecd0", "#739552"), ("#dbe4ee", "#6d8aab")]
HIGHLIGHTS = [(155, 199, 0), (255, 255, 51), (20, 85, 30), (200, 80, 80), (60, 120, 220)]
_cache = {}


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def piece_image(piece_dir, name, code, px=128):
    key = (name, code)
    if key not in _cache:
        png = cairosvg.svg2png(url=str(Path(piece_dir) / name / f"{code}.svg"), output_width=px, output_height=px)
        _cache[key] = Image.open(io.BytesIO(png)).convert("RGBA")
    return _cache[key]


def random_theme(rng):
    if rng.random() < 0.6:
        light, dark = rng.choice(THEMES)
        return hex_rgb(light), hex_rgb(dark)
    base = np.array([rng.randint(0, 255) for _ in range(3)], dtype=float)
    light = tuple(int(v) for v in np.clip(base * 0.3 + 200 + rng.randint(-15, 15), 150, 255))
    dark = tuple(int(v) for v in np.clip(base * 0.55 + 40 + rng.randint(-20, 20), 40, 190))
    return light, dark


def compose_square(piece, bg, rng, size=64, degrade=True):
    img = Image.new("RGB", (size, size), bg)
    if rng.random() < 0.15:                                    # last-move or selection highlight
        col = rng.choice(HIGHLIGHTS)
        overlay = Image.new("RGB", (size, size), col)
        img = Image.blend(img, overlay, rng.uniform(0.25, 0.55))
    if piece is not None:
        scale = rng.uniform(0.72, 1.02)
        p = piece.resize((round(size * scale),) * 2, Image.LANCZOS)
        ox = (size - p.width) // 2 + rng.randint(-3, 3)
        oy = (size - p.height) // 2 + rng.randint(-3, 3)
        img.paste(p, (ox, oy), p)
    d = ImageDraw.Draw(img, "RGBA")
    if piece is None and rng.random() < 0.12:                  # legal-move dot
        r = size * rng.uniform(0.12, 0.18)
        d.ellipse([size / 2 - r, size / 2 - r, size / 2 + r, size / 2 + r], fill=(20, 85, 30, rng.randint(60, 130)))
    elif piece is not None and rng.random() < 0.06:            # capture ring
        d.ellipse([2, 2, size - 3, size - 3], outline=(20, 85, 30, 150), width=4)
    if rng.random() < 0.08:                                    # coordinate letter in a corner
        d.text((size - 12, size - 14), rng.choice("abcdefgh12345678"), fill=(60, 60, 60, 170))
    return degrade_image(img, rng) if degrade else img


def degrade_image(img, rng):
    size = img.size[0]
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.9)))
    arr = np.asarray(img, dtype=np.float32) + np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(0, 4), (size, size, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def compose_with_neighbors(piece_dir, name, center_code, center_light, theme, rng, size=64):
    """A square cut from a 3x3 mini-board with a random crop offset, so neighboring squares leak in at the edges."""
    codes = [("w" if c.isupper() else "b") + c.upper() for c in LABELS[1:]]
    canvas = Image.new("RGB", (3 * size, 3 * size))
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                code, light = center_code, center_light
            else:
                code = None if rng.random() < 0.5 else rng.choice(codes)
                light = center_light if (abs(dr) + abs(dc)) % 2 == 0 else not center_light
            piece = None if code is None else piece_image(piece_dir, name, code)
            canvas.paste(compose_square(piece, theme[0] if light else theme[1], rng, size, degrade=False),
                         ((dc + 1) * size, (dr + 1) * size))
    spread = 3 if rng.random() < 0.5 else 7                        # most crops are close, some are a few percent off
    dx, dy = rng.randint(-spread, spread), rng.randint(-spread, spread)
    return degrade_image(canvas.crop((size + dx, size + dy, 2 * size + dx, 2 * size + dy)), rng)


def make_dataset(piece_dir, sets, per_piece, seed):
    rng = random.Random(seed)
    X, y = [], []
    for name in sets:
        for li, label in enumerate(LABELS):
            code = None if label == "empty" else (("w" if label.isupper() else "b") + label.upper())
            n = per_piece * (3 if code is None else 1) // (1 if code else 3) if code is None else per_piece
            for _ in range(n):
                theme = random_theme(rng)
                light = rng.random() < 0.5
                X.append(square_features(compose_with_neighbors(piece_dir, name, code, light, theme, rng)))
                y.append(li)
    return np.array(X), np.array(y)


def main(piece_dir):
    piece_dir = Path(piece_dir)
    sets = sorted(p.name for p in piece_dir.iterdir() if (p / "wK.svg").exists() and p.name not in SKIP)
    train_sets = [s for s in sets if s not in HOLDOUT]
    print(f"{len(sets)} piece styles; holding out {HOLDOUT}")
    Xall, yall = make_dataset(piece_dir, sets, 90, 3)
    final = MLPClassifier(hidden_layer_sizes=(384, 128), alpha=1e-3, max_iter=45, early_stopping=True, random_state=0)
    final.fit(Xall, yall)
    out = Path("models/board_classifier.joblib")
    out.parent.mkdir(exist_ok=True)
    joblib.dump(final, out, compress=3)
    print(f"saved -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1])
