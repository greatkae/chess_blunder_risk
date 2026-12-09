"""Shared look and small helpers for every page."""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPO_URL = "https://github.com/greatkae/chess_blunder_risk"
BLOG_URL = "https://greatkae.github.io/chess_blunder_risk"

CSS = """
<style>
.block-container, [data-testid='stMainBlockContainer'] {max-width: 1180px !important; padding-top: 4.5rem !important; padding-bottom: 4rem !important;}
.stApp h1, .stApp h2, .stApp h3, .stApp h1 span, .stApp h2 span, .stApp h3 span {font-family: Georgia, 'Times New Roman', serif !important; letter-spacing: -0.01em; color: #1f2328;}
h1 {font-size: 2.5rem; line-height: 1.15;}
h2 {font-size: 1.7rem; margin-top: 1.6rem;}
.eyebrow {color: #b8741a; font-weight: 600; font-size: 0.8rem; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.4rem;}
.lead {font-size: 1.2rem; line-height: 1.6; color: #3d4450; max-width: 46rem;}
.card {background: #ffffff; border: 1px solid #e8e3d6; border-radius: 14px; padding: 1.1rem 1.25rem; height: 100%;}
.card.s {min-height: 8.6rem;}
.card.t {min-height: 15.5rem;}
.card .num {font-family: Georgia, serif; font-size: 2.2rem; color: #257de0; line-height: 1.1;}
.card .lab {color: #5b6270; font-size: 0.92rem; margin-top: 0.25rem; line-height: 1.4;}
.card h4 {font-family: Georgia, serif; margin: 0 0 0.4rem 0; font-size: 1.1rem;}
.card p {color: #3d4450; font-size: 0.95rem; line-height: 1.55; margin: 0;}
.step {display: flex; gap: 1rem; margin: 0 0 1.1rem 0;}
.step .n {flex: 0 0 2.2rem; height: 2.2rem; border-radius: 50%; background: #257de0; color: #fff; display: flex; align-items: center; justify-content: center; font-weight: 600;}
.step h4 {margin: 0 0 0.2rem 0; font-family: Georgia, serif;}
.step p {margin: 0; color: #3d4450; line-height: 1.55;}
.note {border-left: 4px solid #e8a33d; background: #fff8ea; padding: 0.8rem 1rem; border-radius: 0 10px 10px 0; color: #3d4450;}
.foot {color: #7a8190; font-size: 0.85rem; margin-top: 3rem; border-top: 1px solid #e8e3d6; padding-top: 1rem;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def eyebrow(text):
    st.markdown(f'<div class="eyebrow">{text}</div>', unsafe_allow_html=True)


def lead(text):
    st.markdown(f'<div class="lead">{text}</div>', unsafe_allow_html=True)


def stat_cards(items):
    """items: list of (big number, label)."""
    for col, (num, lab) in zip(st.columns(len(items), gap="medium"), items):
        col.markdown(f'<div class="card s"><div class="num">{num}</div><div class="lab">{lab}</div></div>',
                     unsafe_allow_html=True)


def text_cards(items):
    """items: list of (heading, paragraph)."""
    for col, (h, p) in zip(st.columns(len(items), gap="medium"), items):
        col.markdown(f'<div class="card t"><h4>{h}</h4><p>{p}</p></div>', unsafe_allow_html=True)


def steps(items):
    """items: list of (heading, paragraph), numbered."""
    for i, (h, p) in enumerate(items, 1):
        st.markdown(f'<div class="step"><div class="n">{i}</div><div><h4>{h}</h4><p>{p}</p></div></div>',
                    unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def figure(name, caption):
    path = REPORTS / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.caption(f"(Figure {name} is missing from the reports folder.)")


def footer():
    link = f' &nbsp;·&nbsp; <a href="{REPO_URL}">Code on GitHub</a>' if REPO_URL else ""
    st.markdown('<div class="foot">Blunder Risk · Senior project, Data Science, BYU-Idaho · Data: Lichess open '
                f'database (CC0) · Engine: Stockfish{link}</div>', unsafe_allow_html=True)
