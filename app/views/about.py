import streamlit as st
from ui import BLOG_URL, REPO_URL, eyebrow, footer, lead, text_cards

eyebrow("About")
st.title("About this project")
lead("I'm Kwaku, a Data Science senior at BYU-Idaho with a minor in Business Analytics. This is my senior project, built end "
     "to end: from a raw file of games to a model, its validation, and the app you are using.")
st.write("")
text_cards([
    ("What I built", "A pipeline that samples and labels Lichess games, adds engine-based difficulty features, trains and "
     "validates models, and serves them in a web app that reads a board from a screenshot."),
    ("Why it matters", "The same approach, rare events, a defensible label, honest validation and a clear explanation, "
     "applies to churn, fraud and safety problems. Chess provides millions of labeled decisions."),
    ("Tools", "Python, polars, python-chess, Stockfish, scikit-learn, LightGBM, SHAP, Streamlit. "
     "The board reader is a small neural network built with scikit-learn."),
])

st.header("Honest notes")
st.markdown("""
- **One month of data for training.** I checked a later month and other time controls, but not other years.
- **Depth 10 engine.** Faster than strong analysis, and consistent between training and the app.
- **Screenshot reader.** Accuracy was measured on rendered boards. Real screenshots from piece sets it has not seen can
  produce errors, so the app highlights doubtful squares and lets you correct them.
- **Average, not individual.** The estimate describes players at a rating level. It is not a verdict on you.
""")

st.header("Credits")
st.markdown("""
- Game data: the [Lichess open database](https://database.lichess.org), released under CC0.
- Engine: [Stockfish](https://stockfishchess.org).
- Piece artwork used to train the board reader comes from the open-source Lichess piece sets.
""")
b1, b2, _ = st.columns([1, 1, 2])
b1.link_button("Read the project blog", BLOG_URL)
b2.link_button("View the code on GitHub", REPO_URL)
footer()
