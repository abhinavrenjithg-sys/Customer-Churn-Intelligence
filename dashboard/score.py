"""Score a customer: enter details, see the risk, the reasons, and how changes move the score."""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from dashboard import data, theme
from src.explain import HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD

CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["Fiber optic", "DSL", "No"]
PAYMENTS = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
ADD_ONS = ["OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"]

_NEW = {
    "tenure": 2,
    "MonthlyCharges": 95,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
    "PaperlessBilling": True,
    "PhoneService": True,
    "MultipleLines": False,
    "SeniorCitizen": False,
    "Partner": False,
    "Dependents": False,
    "gender": "Female",
    **dict.fromkeys(ADD_ONS, False),
    "StreamingTV": True,
    "StreamingMovies": True,
}
PRESETS: dict[str, dict[str, Any]] = {
    "New, on fiber": _NEW,
    "One year, on DSL": {
        **_NEW,
        "tenure": 14,
        "MonthlyCharges": 55,
        "Contract": "One year",
        "InternetService": "DSL",
        "PaymentMethod": "Bank transfer (automatic)",
        "Partner": True,
        "TechSupport": True,
    },
    "Loyal five years": {
        **_NEW,
        "tenure": 60,
        "MonthlyCharges": 65,
        "Contract": "Two year",
        "InternetService": "DSL",
        "PaymentMethod": "Credit card (automatic)",
        "Partner": True,
        "Dependents": True,
        "TechSupport": True,
        "OnlineSecurity": True,
    },
}


def to_record(form: dict[str, Any]) -> dict[str, Any]:
    """Turns form values into a model record, keeping dependent fields consistent."""

    def yes_no(value: bool) -> str:
        return "Yes" if value else "No"

    has_internet = form["InternetService"] != "No"
    return {
        "gender": form["gender"],
        "SeniorCitizen": int(form["SeniorCitizen"]),
        "Partner": yes_no(form["Partner"]),
        "Dependents": yes_no(form["Dependents"]),
        "tenure": int(form["tenure"]),
        "PhoneService": yes_no(form["PhoneService"]),
        "MultipleLines": yes_no(form["MultipleLines"]) if form["PhoneService"] else "No phone service",
        "InternetService": form["InternetService"],
        **{a: yes_no(form[a]) if has_internet else "No internet service" for a in ADD_ONS},
        "Contract": form["Contract"],
        "PaperlessBilling": yes_no(form["PaperlessBilling"]),
        "PaymentMethod": form["PaymentMethod"],
        "MonthlyCharges": float(form["MonthlyCharges"]),
        "TotalCharges": float(form["MonthlyCharges"] * form["tenure"]),
    }


def possible_changes(record: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Changes a retention team could offer that this customer does not already have."""
    options: list[tuple[str, dict[str, Any]]] = []
    if record["Contract"] == "Month-to-month":
        options.append(("Move to a one-year contract", {"Contract": "One year"}))
    if record["Contract"] != "Two year":
        options.append(("Move to a two-year contract", {"Contract": "Two year"}))
    if "automatic" not in record["PaymentMethod"]:
        options.append(("Switch to automatic payment", {"PaymentMethod": "Credit card (automatic)"}))
    if record["TechSupport"] == "No":
        options.append(("Add tech support", {"TechSupport": "Yes"}))
    if record["OnlineSecurity"] == "No":
        options.append(("Add online security", {"OnlineSecurity": "Yes"}))
    return options


def compare_changes(record: dict[str, Any], base: float) -> list[tuple[str, float]]:
    """New score after each change, best first, keeping only those that lower it by a point or more."""
    options = possible_changes(record)
    if not options:
        return []
    scores = data.get_predictor().predict([{**record, **change} for _, change in options])["churn_probability"]
    results = [(label, float(s)) for (label, _), s in zip(options, scores, strict=True) if base - s >= 0.01]
    return sorted(results, key=lambda r: r[1])


def _load(preset: str) -> None:
    for key, value in PRESETS[preset].items():
        st.session_state[f"in_{key}"] = value


def _form() -> dict[str, Any]:
    s = st.session_state
    if "in_tenure" not in s:
        _load("New, on fiber")

    st.caption("Start from an example")
    with st.container(horizontal=True, gap="small"):
        for name in PRESETS:
            st.button(name, on_click=_load, args=(name,))

    a, b = st.columns(2)
    a.selectbox("Contract", CONTRACTS, key="in_Contract")
    b.selectbox(
        "Internet service", INTERNET, format_func=lambda v: "None" if v == "No" else v, key="in_InternetService"
    )
    a.number_input("Months as a customer", 0, 72, key="in_tenure")
    b.number_input("Monthly bill ($)", 15, 150, step=5, key="in_MonthlyCharges")
    st.selectbox("Payment method", PAYMENTS, key="in_PaymentMethod")

    with st.expander("Add-ons and household"):
        a, b = st.columns(2)
        no_net = s["in_InternetService"] == "No"
        for i, addon in enumerate(ADD_ONS):
            (a, b)[i % 2].checkbox(data.FEATURE_LABELS[addon], key=f"in_{addon}", disabled=no_net)
        a.checkbox("Phone service", key="in_PhoneService")
        b.checkbox("Multiple lines", key="in_MultipleLines", disabled=not s["in_PhoneService"])
        for i, col in enumerate(["Partner", "Dependents", "SeniorCitizen", "PaperlessBilling"]):
            (a, b)[i % 2].checkbox(data.FEATURE_LABELS[col], key=f"in_{col}")
        st.selectbox("Gender", ["Female", "Male"], key="in_gender")
    st.caption("Total billed so far is estimated as months x monthly bill.")
    return {key: s[f"in_{key}"] for key in _NEW}


def score_html(prob: float, band: str, cutoff: int) -> str:
    colour = theme.RISK_COLOURS[band]
    edges = [0.0, MEDIUM_RISK_THRESHOLD, HIGH_RISK_THRESHOLD, 1.0]
    segments = "".join(
        f'<span class="{"on" if name == band else ""}" style="width:{(hi - lo) * 100:.0f}%;background:{c}"></span>'
        for (name, c), lo, hi in zip(reversed(list(theme.RISK_COLOURS.items())), edges[:-1], edges[1:], strict=True)
    )
    return (
        f'<div class="score-line"><span class="num" style="color:{colour}">{prob * 100:.0f}</span>'
        f'<span class="band" style="color:{colour}">{band.replace("Risk", "risk")}</span></div>'
        f'<div class="scale" role="img" aria-label="Risk score {prob * 100:.0f} out of 100">{segments}'
        f'<i style="left:{prob * 100:.1f}%"></i><em style="left:{cutoff}%">Flagged from {cutoff}</em></div>'
    )


def reasons_html(factors: list[dict[str, Any]]) -> str:
    largest = max(abs(f["contribution"]) for f in factors)
    rows = []
    for f in factors:
        column, _, value = f["feature"].partition(": ")
        if column == "SeniorCitizen":
            value = "Yes" if value == "1" else "No"
        elif column in {"MonthlyCharges", "TotalCharges"}:
            value = f"${float(value):,.0f}"
        up = f["contribution"] > 0
        width = abs(f["contribution"]) / largest * 50
        rows.append(
            f"<tr><td>{escape(data.FEATURE_LABELS.get(column, column))}<small>{escape(value)}</small></td>"
            f'<td class="bar"><div><b style="{"left" if up else "right"}:50%;width:{width:.1f}%;'
            f'background:{theme.LEAVE if up else theme.STAY}"></b></div></td>'
            f'<td class="num" style="color:{theme.LEAVE if up else theme.STAY}">{f["contribution"] * 100:+.0f}</td></tr>'
        )
    return f'<table class="rows">{"".join(rows)}</table>'


def changes_html(changes: list[tuple[str, float]], base: float) -> str:
    rows = "".join(
        f"<tr><td>{escape(label)}<small>{base * 100:.0f} to {new * 100:.0f}</small></td>"
        f'<td class="num" style="color:{theme.STAY}">{round(new * 100) - round(base * 100):+d}</td></tr>'
        for label, new in changes
    )
    return f'<table class="rows">{rows}</table>'


def render() -> None:
    st.title("Score a customer")
    theme.lede("Enter what you know about a customer to see how likely they are to leave, and why.")
    cutoff = int(st.session_state.get("cutoff", data.DEFAULT_CUTOFF))

    left, right = st.columns([5, 6], gap="large")
    with left:
        record = to_record(_form())

    result = data.get_predictor().predict_single_with_explanation(record, threshold=cutoff / 100)
    prob = float(result["prediction"]["churn_probability"])
    observed = data.observed_rate_near(data.load_test_scores(), prob)

    with right:
        st.html(score_html(prob, result["prediction"]["risk_category"], cutoff))
        flagged = "Flag for a retention call." if prob >= cutoff / 100 else "No action needed at the current cut-off."
        st.markdown(
            f"**{flagged}** Of the 150 test customers with the closest scores, **{observed:.0%}** actually left.",
            help="The score ranks customers from 0 to 100. It is not a percentage chance, because the model is "
            "tuned to catch more leavers and scores run high. The second figure is what really happened.",
        )

        st.subheader("What might lower the score")
        changes = compare_changes(record, prob)
        if changes:
            st.html(changes_html(changes, prob))
            st.caption("The model's score if only that detail were different. It does not prove the change would work.")
        else:
            st.write("None of the usual offers would lower this customer's score by a point or more.")

    st.header("Why this score")
    expl = result["explanation"]
    factors = pd.DataFrame(expl["top_risk_factors"] + expl["top_protective_factors"])
    factors = factors[factors["contribution"].abs() >= 0.005].sort_values("contribution", ascending=False)
    if factors.empty:
        st.write("No single detail stands out for this customer.")
    else:
        st.caption("Points each detail adds to the score (red) or takes away (teal).")
        st.html(reasons_html(factors.to_dict("records")))
