"""About: data, method and limits."""

from __future__ import annotations

import streamlit as st

from dashboard import data, theme

REPO = "https://github.com/abhinavrenjithg-sys/Customer-Churn-Intelligence"


def render() -> None:
    m = data.load_metrics_and_summary()
    st.title("About this project")
    theme.lede("A portfolio project by Abhinav R that predicts which telecom customers are likely to leave.")
    st.link_button("View the code on GitHub", REPO)

    st.header("Data")
    st.markdown(
        f"The [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): "
        f"{m['train_samples'] + m['test_samples']:,} customers of a fictional telecom company, with their contract, "
        "services, billing and whether they left. It is a single snapshot, so it cannot show trends over time."
    )
    st.header("Method")
    st.markdown(
        f"- {m['train_samples']:,} customers for training and {m['test_samples']:,} held back for the final test\n"
        "- Four models compared with five-fold cross-validation, then the best one tuned\n"
        "- Preprocessing is fitted inside each fold, so no test data leaks into training\n"
        "- SHAP values explain each individual score"
    )
    st.header("Limits")
    st.markdown(
        "- **Scores rank customers.** They are not calibrated percentages.\n"
        "- **Associations are not causes.** Moving someone to a longer contract may not change whether they leave.\n"
        "- **The model sees gender and age group.** Check outcomes for these groups before any real use, "
        "and do not use scores to set prices or refuse service."
    )
