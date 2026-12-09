"""Blunder Risk: a senior data science project on chess blunders.

Run from the project folder:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Blunder Risk", page_icon="♟️", layout="wide")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ui import inject_css  # noqa: E402

inject_css()
pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/try_it.py", title="Try it", icon=":material/target:"),
    st.Page("views/method.py", title="How it works", icon=":material/account_tree:"),
    st.Page("views/results.py", title="Results", icon=":material/bar_chart:"),
    st.Page("views/about.py", title="About", icon=":material/person:"),
]
st.navigation(pages, position="top").run()
