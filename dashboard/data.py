"""Cached data access and the calculations shown on the dashboard.

Every figure on screen is computed here from the dataset or the held-out test set; none are typed into page copy.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import load_raw_data
from src.explain import _original_feature
from src.predict import ChurnPredictor
from src.preprocessing import split_data

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_CUTOFF = 50
MIN_GROUP_SIZE = 30

TENURE_BANDS = ["0-6", "7-12", "13-24", "25-36", "37-48", "49-60", "61-72"]
CHARGE_BANDS = ["Under $30", "$30-50", "$50-70", "$70-90", "$90 and over"]

FEATURE_LABELS = {
    "tenure": "Months as a customer",
    "MonthlyCharges": "Monthly bill",
    "TotalCharges": "Total billed so far",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Has a partner",
    "Dependents": "Has dependents",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}


@st.cache_data
def load_customers() -> pd.DataFrame:
    """The full dataset with a boolean ``left`` column and display bands."""
    df, _ = load_raw_data()
    df = df.copy()
    df["left"] = df["Churn"].eq("Yes")
    df["Months as a customer"] = pd.cut(df["tenure"], [-1, 6, 12, 24, 36, 48, 60, 72], labels=TENURE_BANDS)
    df["Monthly bill"] = pd.cut(df["MonthlyCharges"], [0, 30, 50, 70, 90, np.inf], labels=CHARGE_BANDS, right=False)
    return df


@st.cache_data
def load_metrics_and_summary() -> dict[str, Any]:
    """Metrics recorded when the model was trained."""
    return json.loads((ARTIFACTS_DIR / "model_metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def load_cv_results() -> pd.DataFrame:
    """Five-fold cross-validation summary, one row per model."""
    return pd.read_csv(ARTIFACTS_DIR / "cv_results.csv")


@st.cache_data
def load_importance() -> pd.DataFrame:
    """Global importance summed from encoded columns back to the original feature."""
    df = pd.read_csv(ARTIFACTS_DIR / "feature_importance.csv")
    df["label"] = df["feature"].map(_original_feature).map(lambda c: FEATURE_LABELS.get(c, c))
    return df.groupby("label", as_index=False)["importance"].sum().sort_values("importance", ascending=False)


@st.cache_resource
def get_predictor() -> ChurnPredictor:
    return ChurnPredictor()


@st.cache_data
def load_test_scores() -> pd.DataFrame:
    """Score (0-1) and actual outcome for each customer in the held-out test set."""
    df, _ = load_raw_data()
    _, x_test, _, y_test = split_data(df, test_size=0.20, random_state=42)
    scores = get_predictor().predict(x_test)["churn_probability"].to_numpy()
    return pd.DataFrame({"score": scores, "left": np.asarray(y_test).astype(bool)})


def rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Share who left and group size for each value of ``column``."""
    out = df.groupby(column, observed=True)["left"].agg(rate="mean", customers="size").reset_index()
    return out.rename(columns={column: "group"})


def outcomes_at(scores: pd.DataFrame, cutoff: float) -> dict[str, int]:
    """Counts of caught / missed leavers and false alarms at a cut-off (0-1)."""
    flagged = scores["score"] >= cutoff
    left = scores["left"]
    return {
        "caught": int((flagged & left).sum()),
        "missed": int((~flagged & left).sum()),
        "false_alarms": int((flagged & ~left).sum()),
        "left_alone": int((~flagged & ~left).sum()),
    }


def observed_rate_near(scores: pd.DataFrame, score: float, neighbours: int = 150) -> float:
    """Share who actually left among the test customers with the closest scores.

    The model is trained with balanced class weights, so raw scores run higher than real churn rates.
    This translates a score into what happened to similar customers.
    """
    nearest = (scores["score"] - score).abs().nsmallest(neighbours).index
    return float(scores.loc[nearest, "left"].mean())
