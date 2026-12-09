import pandas as pd
import streamlit as st
from ui import REPORTS, eyebrow, figure, footer, lead, note, stat_cards

eyebrow("Results")
st.title("What the model learned")
lead("Position difficulty carries most of the signal. Ratings help a little and the clock helps a little more. "
     "The pattern holds in three tests I designed to break it.")
st.write("")
stat_cards([
    ("0.244", "average precision of the full model (a lift of 5.1x over the 4.8% blunder rate)"),
    ("0.853", "ROC-AUC: a random blunder outranks a random safe move 85% of the time"),
    ("0.151", "log loss, with predictions that match actual rates closely"),
])

st.header("What each ingredient adds")
figure("model_comparison.png", "Average precision on held-out games. Higher is better.")
csv = REPORTS / "model_results.csv"
if csv.exists():
    df = pd.read_csv(csv)
    df.columns = ["Features", "Model", "PR-AUC", "ROC-AUC", "Log loss", "Brier"]
    st.dataframe(df, hide_index=True, use_container_width=True)
st.write("Rating alone is nearly uninformative (0.064). The clock adds a little (0.080). Position difficulty "
         "multiplies the score by about three (0.225), and the full model reaches 0.244, 3.8 times the rating-only score. LightGBM beats logistic regression "
         "once difficulty is included, which suggests the features interact.")

st.header("What drives the estimate")
c1, c2 = st.columns(2)
with c1:
    figure("shap_importance.png", "Average influence of each input on predictions.")
with c2:
    figure("calibration.png", "When the model says 10%, about 10% of those moves are blunders.")

st.header("Does it hold up?")
t1, t2, t3, t4 = st.tabs(["Other time controls", "A different month", "Balanced positions", "The clock"])
with t1:
    st.write("I trained on blitz games and tested on rapid and bullet games the model never saw. Difficulty features keep "
             "a lift of 4.4x to 5.5x. Rating alone stays at 1.1x to 1.4x. Clock features transfer unreliably: "
             "a blitz-trained model under-predicts blunder rates in rapid and bullet.")
    figure("validation_timecontrol.png", "Transfer from blitz to other time controls.")
with t2:
    st.write("I repeated the whole pipeline on May 2018, a month the model never saw. The full model scores 0.228 "
             "(a 4.6x lift), compared with 0.244 (5.1x) on held-out 2017 games. ROC-AUC is 0.847 against 0.853. "
             "The model predicts an average of 4.87% when the actual rate is 4.92%.")
    figure("validation_month.png", "Same model, a later month.")
with t3:
    st.write("Many positions are lopsided, where one side is clearly winning or losing, and those are easy to call. "
             "Restricting to balanced positions (best-move win probability between 20% and 80%) the full model still "
             "scores 0.234, a lift of 4.85x, against 0.068 for rating alone.")
with t4:
    st.write("Blunder rates fall as players have more time left, from 8.4% with under 10 seconds to 3.8% with more than "
             "5 minutes. Part of that is a mix effect: slower games contain different players and positions.")
    figure("blunder_by_clock_timecontrol.png", "Blunder rate by clock remaining, split by time control.")

st.header("Limits")
note("The estimate comes from one month of 2017 for training and one later month for checking, on Lichess rated games with "
     "engine analysis. Stockfish runs at depth 10, so \"difficulty\" is difficulty as a fast engine sees it. "
     "The screenshot reader was tested on synthetic boards and assumes no castling rights or en passant. "
     "Results describe groups of players and positions, not any single move.")
footer()
