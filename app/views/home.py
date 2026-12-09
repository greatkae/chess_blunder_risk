import streamlit as st
from ui import eyebrow, footer, lead, stat_cards, text_cards

eyebrow("Senior project · Data Science · BYU-Idaho")
st.title("When do chess players blunder?")
lead("Every player blunders sometimes. I wanted to know when. Using more than a million moves from Lichess and a chess "
     "engine, I built a model that estimates how likely a player at your rating is to blunder in a given position, "
     "and shows what drives that risk.")
st.write("")
b1, b2, _ = st.columns([1, 1, 3])
b1.page_link("views/try_it.py", label="Try the predictor", icon=":material/target:")
b2.page_link("views/method.py", label="How it works", icon=":material/account_tree:")

st.write("")
stat_cards([
    ("1.25M", "moves labeled from 20,000 random Lichess games"),
    ("4.7%", "of moves are blunders, about 1 in 21"),
    ("5x", "better than random guessing at ranking risky moves. Rating alone reaches 1.3x."),
    ("3", "separate checks that the result holds up"),
])

st.header("The short version")
text_cards([
    ("The question", "A blunder is a move that throws away a large share of your chances. I define it as a drop of "
     "more than 20 percentage points in win probability. Which positions, ratings and clock situations make that "
     "more likely?"),
    ("What I found", "Position difficulty dominates. A rating alone barely helps (1.3x better than guessing the "
     "average). Adding how hard the position is for the player to move, measured with Stockfish, lifts that to about 5x. "
     "The clock adds a small, less stable amount."),
    ("What you can do", "Upload a screenshot of any board, set your rating and the time left, and see the estimate "
     "with the reasons behind it. The app reads the board from the picture and lets you correct any square."),
])

st.header("Explore")
c1, c2, c3 = st.columns(3)
c1.page_link("views/try_it.py", label="Try it", icon=":material/target:")
c2.page_link("views/method.py", label="How it works", icon=":material/account_tree:")
c3.page_link("views/results.py", label="Results", icon=":material/bar_chart:")
footer()
