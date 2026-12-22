"""Customer Churn Intelligence dashboard.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import logging

import streamlit as st

from dashboard import about, model, overview, score, segments, theme
from dashboard.data import get_predictor
from src.predict import ModelArtifactNotFoundError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

st.set_page_config(page_title="Customer Churn Intelligence", page_icon=":material/person_remove:", layout="wide")
theme.apply()
st.logo("static/logo.svg", size="medium")

try:
    get_predictor()
except ModelArtifactNotFoundError:
    st.error("The trained model is missing. Run `python main.py` to train it, then reload this page.")
    st.stop()

st.navigation(
    [
        st.Page(overview.render, title="Overview", url_path="overview", default=True),
        st.Page(segments.render, title="Segments", url_path="segments"),
        st.Page(score.render, title="Score a customer", url_path="score"),
        st.Page(model.render, title="Model", url_path="model"),
        st.Page(about.render, title="About", url_path="about"),
    ],
    position="top",
).run()
