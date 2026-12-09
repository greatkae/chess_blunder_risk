import streamlit as st
from ui import eyebrow, footer, lead, note, steps

eyebrow("Method")
st.title("How it works")
lead("The project goes from a raw file of 11.7 million games to a number on your screen. Each step is below, "
     "in plain language first and detail after.")
st.write("")
steps([
    ("Start with real games",
     "Lichess publishes every rated game it hosts. I used May 2017: 11,693,919 games. Only about 8.2% (957,369) include "
     "engine evaluations, which I need to judge moves, so I drew 20,000 of those games uniformly at random. "
     "Taking the first games in the file would bias the sample toward one time of the month."),
    ("Decide what a blunder is",
     "For each move I convert the engine's evaluation into a win probability, then measure how much the mover's chances "
     "fell. A drop of more than 20 percentage points counts as a blunder. That gives 1,254,154 labeled moves, "
     "of which 4.56% are blunders. I also tested thresholds of 10, 15 and 30 points to confirm the story does not "
     "depend on that choice."),
    ("Measure how hard the position is",
     "Before each move, Stockfish (depth 10, top 5 moves) describes the position: how many legal moves exist, how far "
     "the best move is ahead of the second best, how many moves are nearly as good, how much the top 5 differ, "
     "how many pieces remain, material balance, and whether the player is in check. None of this uses the move that "
     "was actually played, so it is knowable before the player decides."),
    ("Add the human factors",
     "Both players' ratings, the time control, and the clock. The clock feature uses the time left before the move, "
     "because the clock after a move would leak information about how long the player thought."),
    ("Train and compare models",
     "I compared a logistic regression, which is simple and readable, with LightGBM, a gradient-boosted tree model that "
     "captures interactions. Every comparison keeps whole games together in either training or testing, so a game is never "
     "split across both. Four feature sets show what each ingredient adds: rating only, plus clock, plus difficulty, "
     "and all three."),
    ("Read the board from a picture",
     "A small neural network classifies each of the 64 squares into one of 13 classes (six piece types per side, plus empty). "
     "It trained on pieces rendered from 41 Lichess piece styles with different board colors, highlights and noise. "
     "A separate step finds the board in the screenshot and detects whether Black is at the bottom. "
     "Squares the reader doubts are highlighted, and you can fix any of them."),
])

st.header("Definitions")
with st.expander("What is win probability?"):
    st.write("The engine scores a position in centipawns, a hundredth of a pawn. I convert that to a chance of winning with "
             "the logistic curve 1 / (1 + exp(-0.00368 × centipawns)), the same shape Lichess uses. "
             "An even position is 50%. A blunder is a move after which the mover's number is more than 0.20 lower.")
with st.expander("What does the 5x mean?"):
    st.write("The measure is average precision (PR-AUC), which rewards putting real blunders near the top of a ranked list. "
             "A model with no skill scores about the blunder rate, 4.8% on the test set. Dividing by that rate gives the "
             "\"lift\". The full model scores 0.244, a lift of 5.1x. Rating alone scores 0.064, a lift of 1.3x.")
with st.expander("What are the bars in the 'What drives this estimate' chart?"):
    st.write("They are SHAP values. Each bar shows how much one input pushed this position's estimate above (right) "
             "or below (left) the model's baseline. They explain the model, which is not the same as cause and effect.")
with st.expander("What is a FEN?"):
    st.write("A short text code for a chess position. The screenshot reader builds one for you. The app also accepts a "
             "FEN typed directly.")

note("<b>Scope.</b> The model describes typical players at a given rating in Lichess rated games. It estimates risk for a "
     "position. It does not judge any single move.")
footer()
