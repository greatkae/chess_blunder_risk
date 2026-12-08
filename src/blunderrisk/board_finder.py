"""Find the chess board in a screenshot from the repeating edges of its 8x8 squares.

Every vertical line of the grid is an edge in every row (light and dark squares alternate), and the same
holds horizontally. Pieces add edges inside squares, but not at 9 equally spaced positions. So the board is
the square window whose 9 grid lines in each direction carry the most edge strength.
"""
import numpy as np
from PIL import Image

WORK = 640          # the search runs on a copy no larger than this


def _edge_profiles(gray):
    """Column and row profiles of strong edges, where a pixel counts when its neighbor differs clearly."""
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    gx = np.where(gx > 6, gx, 0.0)                    # ignore faint texture and noise
    gy = np.where(gy > 6, gy, 0.0)
    return gx.sum(axis=0), gy.sum(axis=1)


def _comb(profile, step, keep=5):
    """Best starts and scores for 9 equally spaced lines `step` apart (a board of 8 squares).

    The score adds up the 7 weakest of the 9 lines, so a window must have strong edges on nearly all of its
    lines. That rules out a small window that only touches a few real grid lines. The `keep` best starts that
    are at least half a square apart are returned, best first.
    """
    n = len(profile)
    span = 8 * step
    if n - span <= 0:
        return []
    cs = np.concatenate([[0.0], np.cumsum(profile)])
    starts = np.arange(0, n - span)
    lines = starts[:, None] + step * np.arange(9)[None, :]
    strength = cs[np.minimum(lines + 2, n)] - cs[np.maximum(lines - 1, 0)]     # each line is 3 pixels wide
    score = np.sort(strength, axis=1)[:, :7].sum(axis=1)
    out = []
    for i in np.argsort(score)[::-1]:
        if all(abs(int(starts[i]) - o[1]) >= step // 2 for o in out):
            out.append((float(score[i]), int(starts[i])))
            if len(out) == keep:
                break
    return out


def checker_score(rgb, x0, y0, step):
    """How well the 8x8 window alternates between two square colors. High for a real board, low if it includes page."""
    h, w, _ = rgb.shape
    if x0 < 0 or y0 < 0 or x0 + 8 * step >= w or y0 + 8 * step >= h:
        return -1.0
    inset = max(2, int(step * 0.12))
    colors = np.zeros((8, 8, 3))
    for r in range(8):
        for c in range(8):
            xs, ys = x0 + c * step, y0 + r * step
            patches = [rgb[ys + dy:ys + dy + 3, xs + dx:xs + dx + 3].reshape(-1, 3)
                       for dy in (inset, step - inset - 3) for dx in (inset, step - inset - 3)]
            colors[r, c] = np.median(np.concatenate(patches), axis=0)
    parity = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(bool)
    a, b = colors[~parity], colors[parity]
    between = np.linalg.norm(a.mean(axis=0) - b.mean(axis=0))
    within = np.sqrt((a.var(axis=0).sum() + b.var(axis=0).sum()) / 2)
    return between / (within + 3.0)


def _fit_lines(profile, start, step, reach=3):
    """Snap the 9 grid lines to the nearest edge peak and fit one evenly spaced grid through them.

    Returns (first line position, square size) at sub-pixel precision.
    """
    n = len(profile)
    pos, wts = [], []
    for k in range(9):
        expected = start + k * step
        lo, hi = max(0, int(expected - reach)), min(n, int(expected + reach) + 1)
        if hi - lo < 2:
            continue
        j = lo + int(np.argmax(profile[lo:hi]))
        pos.append((k, j + 0.5))                      # an edge between pixel j and j + 1 sits at j + 0.5
        wts.append(profile[j])
    if len(pos) < 4:
        return float(start), float(step)
    k = np.array([p[0] for p in pos], dtype=float)
    x = np.array([p[1] for p in pos])
    w = np.sqrt(np.array(wts) + 1e-9)
    slope, intercept = np.polyfit(k, x, 1, w=w)
    return float(intercept), float(slope)


def _refine_comb(profile, start, step, reach=8):
    """Scan nearby starts and sizes with 1-pixel lines and keep the strongest set of 9 lines."""
    n = len(profile)
    best = (-1.0, start, step)
    for st in (step - 1, step, step + 1):
        if st < 8:
            continue
        for s0 in range(max(0, start - reach), min(n - 8 * st - 1, start + reach) + 1):
            idx = s0 + st * np.arange(9)
            strength = np.sort(profile[idx] + 0.5 * (profile[np.maximum(idx - 1, 0)] + profile[np.minimum(idx + 1, n - 1)]))
            score = strength[:7].sum()
            if score > best[0]:
                best = (score, s0, st)
    return best[1], best[2]


def find_board(img):
    """Return (left, top, right, bottom) in pixels of the original image, or None when nothing board-like is found."""
    scale = min(1.0, WORK / max(img.size))
    small = img.convert("RGB").resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32)
    gray = rgb.mean(axis=2)
    px, py = _edge_profiles(gray)
    h, w = gray.shape
    lo, hi = max(8, round(min(w, h) * 0.40 / 8)), int(min(w, h) / 8)
    cands = []
    for step in range(lo, hi + 1):
        xs, ys = _comb(px, step), _comb(py, step)
        if not xs or not ys:
            continue
        best_x, best_y = xs[0][0], ys[0][0]
        for sx, x0 in xs:
            for sy, y0 in ys:
                if sx >= 0.8 * best_x and sy >= 0.8 * best_y:         # strong enough to be the board
                    cands.append((sx + sy, x0, y0, step))
    if not cands:
        return None
    cands.sort(reverse=True)
    top = cands[:24]
    scored = []
    for total, x0, y0, step in top:
        x0, sx0 = _refine_comb(px, x0, step)
        y0, sy0 = _refine_comb(py, y0, step)
        scored.append((checker_score(rgb, x0, y0, sx0) + 1e-6 * total, x0, y0, sx0, sy0))
    _, x0, y0, sx0, sy0 = max(scored)
    fx, sx = _fit_lines(px, x0, sx0, reach=2)
    fy, sy = _fit_lines(py, y0, sy0, reach=2)
    box = (fx, fy, fx + 8 * sx, fy + 8 * sy)
    return tuple(round(v / scale) for v in box)
