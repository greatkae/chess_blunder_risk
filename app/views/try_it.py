"""Try it page: upload a board, set the game, read the blunder-risk estimate."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # lets the app find the blunderrisk package when hosted

import chess
import chess.svg
import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
import streamlit as st
from streamlit_cropper import st_cropper
from PIL import Image, ImageDraw

from blunderrisk import features as F
from blunderrisk.board_finder import find_board
from blunderrisk.board_reader import MODEL_PATH as BOARD_MODEL_PATH
from blunderrisk.board_reader import load_classifier, make_fen, read_board

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "blunder_lgbm.joblib"
AVERAGE_RISK = 0.047          # average blunder rate in the training data
BLUE, AMBER, INK, MUTED = "#257de0", "#e8a33d", "#191919", "#666666"

SQUARES = [chess.square_name(sq) for sq in chess.SQUARES_180]
PIECE_CHOICES = {"Empty": None, "White pawn": "P", "White knight": "N", "White bishop": "B", "White rook": "R",
                 "White queen": "Q", "White king": "K", "Black pawn": "p", "Black knight": "n", "Black bishop": "b",
                 "Black rook": "r", "Black queen": "q", "Black king": "k"}
SOURCES = ["Upload a screenshot", "Type a FEN", "Try an example"]
DOUBT = 0.85          # squares the reader is less sure of than this are highlighted

EXAMPLES = {
    "Opening (after 1.e4 e5 2.Nf3 Nc6)": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "Middlegame (Italian, Black to move)": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
    "Rook endgame": "8/5pk1/6p1/3R4/8/6P1/5PK1/3r4 w - - 0 40",
}
TIME_CONTROLS = {
    "Bullet 1+0": (60, 0), "Blitz 3+0": (180, 0), "Blitz 5+3": (300, 3),
    "Rapid 10+0": (600, 0), "Rapid 15+10": (900, 10), "Classical 30+0": (1800, 0),
}
NAMES = {
    "mover_elo": "Your rating", "opp_elo": "Opponent rating", "n_legal": "Number of legal moves",
    "gap_best_second": "Gap between best and 2nd-best move", "n_good_moves": "Near-best moves (of top 5)",
    "wp_range_top5": "Spread across the top 5 moves", "best_wp": "Position evaluation",
    "n_pieces": "Pieces on the board", "material_balance": "Material balance",
    "in_check_int": "In check", "ply": "Move number", "clock_before": "Time left (seconds)",
    "clock_frac": "Time left (share of game)", "is_bullet": "Bullet game", "is_blitz": "Blitz game",
    "is_rapid": "Rapid game",
}


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"], shap.TreeExplainer(bundle["model"])


@st.cache_resource
def start_engine():
    F.init_worker(10)      # same depth as the training features
    return True


@st.cache_data(show_spinner=False, max_entries=200)
def analyse_position(fen):
    """Stockfish features for one position. Cached, and the engine starts fresh, so a position always scores the same."""
    return F.position_features(chess.Board(fen), fresh=True)


def parse_clock(text):
    """'9:30' -> 570 seconds, '1:05:00' -> 3900, '45' -> 45. Returns None when the text is not a time."""
    try:
        nums = [float(p) for p in text.strip().split(":")]
    except ValueError:
        return None
    if not 1 <= len(nums) <= 3 or any(n < 0 for n in nums) or any(n >= 60 for n in nums[1:]):
        return None
    total = 0.0
    for n in nums:
        total = total * 60 + n
    return total if total > 0 else None


def fmt_clock(seconds):
    m, sec = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def time_category(base, inc):
    est = base + 40 * inc
    return "Bullet" if est < 180 else "Blitz" if est < 480 else "Rapid" if est < 1500 else "Classical"


def feature_row(pos, mover_elo, opp_elo, ply, clock, base, inc):
    est, cat = base + 40 * inc, time_category(base, inc)
    return {**{k: pos[k] for k in ("n_legal", "n_pieces", "material_balance", "best_wp",
                                   "gap_best_second", "n_good_moves", "wp_range_top5")},
            "in_check_int": int(pos["in_check"]), "mover_elo": mover_elo, "opp_elo": opp_elo,
            "ply": ply, "clock_before": clock, "clock_frac": clock / est,
            "is_bullet": int(cat == "Bullet"), "is_blitz": int(cat == "Blitz"), "is_rapid": int(cat == "Rapid")}


def predict(model, names, row):
    return float(model.predict_proba(np.array([[row[n] for n in names]], dtype=float))[:, 1][0])


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def contribution_chart(explainer, names, row, top=7):
    x = np.array([[row[n] for n in names]], dtype=float)
    vals = explainer.shap_values(x)
    vals = (vals[1] if isinstance(vals, list) else vals)[0]
    order = np.argsort(np.abs(vals))[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=150)
    ax.barh([NAMES[names[i]] for i in order], [vals[i] for i in order],
            color=[AMBER if vals[i] > 0 else BLUE for i in order], height=0.65)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("Raises risk (right)  /  lowers risk (left)", color=MUTED, fontsize=9)
    style(ax)
    fig.tight_layout()
    return fig


def clock_chart(model, names, row, base, inc, clock):
    est = base + 40 * inc
    secs = np.linspace(3, max(base, clock, 30), 40)
    risk = [predict(model, names, {**row, "clock_before": s, "clock_frac": s / est}) * 100 for s in secs]
    fig, ax = plt.subplots(figsize=(6, 3.0), dpi=150)
    ax.plot(secs, risk, color=BLUE, linewidth=2)
    ax.scatter([clock], [predict(model, names, row) * 100], color=AMBER, zorder=3, s=45)
    ax.set_xlabel("Time left (seconds)", color=MUTED, fontsize=9)
    ax.set_ylabel("Blunder risk (%)", color=MUTED, fontsize=9)
    ax.grid(True, color="#e3e3e3", linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.spines["bottom"].set_color("#e3e3e3")
    fig.tight_layout()
    return fig


@st.cache_resource
def board_classifier():
    return load_classifier()


def grid_preview(img, box, width=360):
    """The screenshot with the chosen board area outlined and divided into the 8x8 grid the reader will use."""
    prev = img.copy().convert("RGB")
    d = ImageDraw.Draw(prev, "RGBA")
    l, t, r, b = box
    lw = max(2, prev.width // 250)
    d.rectangle(box, outline=(232, 163, 61, 255), width=lw + 1)
    for i in range(1, 8):
        x, y = l + (r - l) * i / 8, t + (b - t) * i / 8
        d.line([(x, t), (x, b)], fill=(232, 163, 61, 190), width=lw)
        d.line([(l, y), (r, y)], fill=(232, 163, 61, 190), width=lw)
    scale = width / prev.width
    return prev.resize((width, max(1, round(prev.height * scale))))


def screenshot_position(left_col):
    """Upload flow. Returns (board or None, status message)."""
    with left_col:
        up = st.file_uploader("Board screenshot", type=["png", "jpg", "jpeg", "webp"],
                              help="Lichess and chess.com screenshots work best. Include the whole board.")
        if up is None:
            st.info("Upload a screenshot of a chess board to begin.")
            return None
        img = Image.open(up).convert("RGB")
        if max(img.size) > 1400:                                   # keep the reader fast
            img.thumbnail((1400, 1400))
        img_id = f"{up.name}-{up.size}"
        if st.session_state.get("img_id") != img_id:
            st.session_state.img_id, st.session_state.fixes = img_id, {}

        w, h = img.size
        if f"auto_{img_id}" not in st.session_state:                  # find the board once per picture
            st.session_state[f"auto_{img_id}"] = find_board(img) or (0, 0, w, h)
        auto = st.session_state[f"auto_{img_id}"]
        with st.expander("Board found automatically. Drag the box or its corners if the grid is off.", expanded=True):
            shown = img.copy()
            shown.thumbnail((400, 400))                               # the picker works on a reduced copy
            f = img.width / shown.width
            cb = st_cropper(shown, realtime_update=True, box_color="#e8a33d", aspect_ratio=(1, 1),
                            return_type="box", stroke_width=3, key=f"crop_{img_id}",
                            default_coords=(round(auto[0] / f), round(auto[2] / f),
                                            round(auto[1] / f), round(auto[3] / f)))
            box = (round(cb["left"] * f), round(cb["top"] * f),
                   round((cb["left"] + cb["width"]) * f), round((cb["top"] + cb["height"]) * f))
            if box[2] - box[0] < 80 or box[3] - box[1] < 80:
                st.warning("The box is too small. Drag a corner outward.")
                return None
            st.image(grid_preview(img, box), caption="Orange grid = the 64 squares the app will read")
        o1, o2 = st.columns(2)
        flip_key = f"flip_{img_id}"
        if flip_key not in st.session_state:                          # guess the orientation: where are the white pieces?
            rough, _, _ = read_board(img, box, board_classifier(), refine=False)
            rows = rough.split("/")
            st.session_state[flip_key] = (sum(c.isupper() for r in rows[:4] for c in r)
                                          > sum(c.isupper() for r in rows[4:] for c in r))
        black_bottom = o1.checkbox("Black is at the bottom (auto-detected)", key=flip_key)
        white_to_move = o2.radio("Side to move", ["White", "Black"], horizontal=True) == "White"
        fullmove = st.number_input("Move number", 1, 200, 20, help="Counted the usual way: both players' moves make one move number.")

        with st.spinner("Reading the board..."):
            placement, conf, used_box = read_board(img, box, board_classifier(), black_at_bottom=black_bottom)
        board = chess.Board(make_fen(placement, white_to_move, int(fullmove)))
        for sq, symbol in st.session_state.fixes.items():
            board.set_piece_at(chess.parse_square(sq), chess.Piece.from_symbol(symbol) if symbol else None)

        doubtful = [chess.square(c, 7 - r) for r in range(8) for c in range(8) if conf[r * 8 + c] < DOUBT
                    and chess.square_name(chess.square(c, 7 - r)) not in st.session_state.fixes]
        st.markdown("**What the app read**")
        st.image(chess.svg.board(board, size=380, fill={sq: "#e8a33d99" for sq in doubtful}), width=380)
        if doubtful:
            st.caption("Orange squares are the ones the app is least sure about. Check them against your screenshot.")
        else:
            st.caption("Compare this board with your screenshot. Fix any square that differs.")

        with st.expander("Fix a square"):
            f1, f2, f3 = st.columns([1, 2, 1])
            sq = f1.selectbox("Square", SQUARES, key="fix_sq")
            piece = f2.selectbox("Piece", list(PIECE_CHOICES), key="fix_piece")
            if f3.button("Fix", use_container_width=True):
                st.session_state.fixes[sq] = PIECE_CHOICES[piece]
                st.rerun()
            if st.session_state.fixes:
                st.write("Fixes: " + ", ".join(f"{a} = {PIECE_CHOICES_REV[v]}" for a, v in st.session_state.fixes.items()))
                if st.button("Clear all fixes"):
                    st.session_state.fixes = {}
                    st.rerun()
    return board


PIECE_CHOICES_REV = {v: k for k, v in PIECE_CHOICES.items()}


st.title("Try it")
st.write("Upload a screenshot of any position, tell the app who is playing and how much time is left, "
         "and it estimates how likely a player at that rating is to blunder on the next move.")

if not BOARD_MODEL_PATH.exists():
    st.error("Board reader not found: models/board_classifier.joblib is missing.")
    st.stop()
if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python src/blunderrisk/train.py ...` first to create models/blunder_lgbm.joblib.")
    st.stop()
model, names, explainer = load_model()
start_engine()

left, right = st.columns([1.1, 1], gap="large")
with left:
    source = st.radio("Position", SOURCES, horizontal=True)
    board, fen = None, ""
    if source == "Type a FEN":
        fen = st.text_input("FEN", placeholder="Paste a FEN here")
    elif source == "Try an example":
        fen = EXAMPLES[st.selectbox("Example", list(EXAMPLES))]
    else:
        board = screenshot_position(st.container())

with right:
    st.subheader("Your game")
    c1, c2 = st.columns(2)
    mover_elo = c1.slider("Your rating", 800, 2600, 1500, 25)
    opp_elo = c2.slider("Opponent rating", 800, 2600, 1500, 25)
    c3, c4 = st.columns(2)
    tc_name = c3.selectbox("Time control", list(TIME_CONTROLS), index=1)
    base, inc = TIME_CONTROLS[tc_name]
    clock_text = c4.text_input("Time left (m:ss)", value=fmt_clock(max(base, 30) // 2), key=f"clock_{tc_name}",
                               help="Type minutes and seconds, like 9:30. A plain number counts as seconds.")
    clock = parse_clock(clock_text)
    if clock is None:
        st.warning("Enter the time left as minutes:seconds, for example 9:30.")
        st.stop()

if source != "Upload a screenshot":
    try:
        board = chess.Board(fen) if fen.strip() else None
    except ValueError:
        board = None
if board is None:
    with right:
        st.info("Add a position to see the risk estimate.")
    st.stop()
if not board.is_valid() or board.legal_moves.count() == 0:
    with right:
        st.warning("This position is not legal, so no estimate is shown. Check that each side has exactly one king, "
                   "that no pawn stands on the first or last rank, and that the side to move is right. "
                   "On a screenshot, use 'Fix a square' to correct misread pieces.")
    st.stop()

pos = analyse_position(board.fen())
row = feature_row(pos, mover_elo, opp_elo, board.ply() + 1, clock, base, inc)
risk = predict(model, names, row)

with left:
    if source != "Upload a screenshot":
        st.image(chess.svg.board(board, size=380), width=380)
    st.caption(f"{'White' if board.turn else 'Black'} to move")

with right:
    m1, m2, m3 = st.columns(3)
    m1.metric("Blunder risk", f"{risk:.1%}")
    m2.metric("Versus average", f"{risk / AVERAGE_RISK:.1f}x", help=f"The average move in the training data has a {AVERAGE_RISK:.1%} risk.")
    m3.metric("Near-best moves", f"{pos['n_good_moves']} of {min(5, pos['n_legal'])}",
              help="Moves within 10 win-probability points of the engine's best, out of its top 5.")
    st.subheader("What drives this estimate")
    st.pyplot(contribution_chart(explainer, names, row))
    st.subheader("How the clock changes it")
    st.pyplot(clock_chart(model, names, row, base, inc, clock))

st.divider()
st.caption("A blunder is a move that lowers the mover's win probability by more than 20 points. The model was trained on "
           "Lichess rated games from May 2017 that have engine analysis, with position difficulty measured by Stockfish. "
           "It estimates risk for typical players at a given rating. It does not judge any single move.")
