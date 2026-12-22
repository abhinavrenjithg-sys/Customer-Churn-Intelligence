"""Overview: who left, when, and where it concentrates."""

from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data, theme

CONTRACT_COLOURS = {"Month-to-month": theme.LEAVE, "One year": theme.MIDDLE, "Two year": theme.STAY}


def tenure_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for contract, colour in CONTRACT_COLOURS.items():
        rates = data.rate_by(df[df["Contract"] == contract], "Months as a customer")
        rates = rates[rates["customers"] >= data.MIN_GROUP_SIZE]
        fig.add_scatter(
            x=rates["group"].astype(str),
            y=rates["rate"],
            customdata=rates["customers"],
            mode="lines+markers",
            line={"color": colour, "width": 3},
            marker={"size": 8},
            name=contract,
            hovertemplate=f"<b>{contract}</b>, months %{{x}}<br>%{{y:.0%}} of %{{customdata:,}} left<extra></extra>",
        )
        first = rates.iloc[0]
        fig.add_annotation(
            x=str(first["group"]),
            y=first["rate"],
            text=f"<b>{contract}</b>",
            font={"color": colour},
            showarrow=False,
            xanchor="left",
            yshift=18,
        )
    fig.update_xaxes(
        title="Months as a customer", categoryorder="array", categoryarray=data.TENURE_BANDS, showgrid=False
    )
    fig.update_yaxes(range=[-0.015, 0.65], tickvals=[0, 0.2, 0.4, 0.6])
    return theme.style(fig, 380, percent_axis="y")


def gaps_html(df: pd.DataFrame) -> str:
    """For each attribute, the group that leaves least and the group that leaves most, on a 0-50% scale."""
    rows = []
    for col in ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "TechSupport"]:
        rates = data.rate_by(df[df[col] != "No internet service"], col).sort_values("rate")
        rows.append((data.FEATURE_LABELS[col], rates.iloc[0], rates.iloc[-1]))
    rows.sort(key=lambda r: r[1]["rate"] - r[2]["rate"])

    def name(group: str) -> str:
        return {"No": "Without", "Yes": "With"}.get(group, group)

    html = []
    for label, low, high in rows:
        lo, hi = low["rate"] * 200, high["rate"] * 200
        html.append(
            f'<div class="gap-row"><b>{escape(label)}</b><div><div class="gap-ends">'
            f'<span style="color:{theme.STAY}">{escape(name(low["group"]))} {low["rate"]:.0%}</span>'
            f'<span style="color:{theme.LEAVE}">{escape(name(high["group"]))} {high["rate"]:.0%}</span></div>'
            f'<div class="gap-track"><i style="left:{lo:.1f}%;width:{hi - lo:.1f}%"></i>'
            f'<u style="left:{lo:.1f}%;background:{theme.STAY}"></u>'
            f'<u style="left:{hi:.1f}%;background:{theme.LEAVE}"></u></div></div></div>'
        )
    return f'<div class="gaps">{"".join(html)}</div>'


def render() -> None:
    df = data.load_customers()
    left = df["left"]
    contract = data.rate_by(df, "Contract").set_index("group")["rate"]
    early = df["tenure"] <= 6
    lost, billed = df.loc[left, "MonthlyCharges"].sum(), df["MonthlyCharges"].sum()

    st.title(f"{left.mean():.0%} of customers left. Most were on monthly contracts.")
    theme.lede(
        f"Month-to-month customers left at <b>{contract['Month-to-month']:.0%}</b>, "
        f"against <b>{contract['Two year']:.0%}</b> on two-year contracts. "
        f"The first six months are the riskiest: <b>{left[early].mean():.0%}</b> of customers that new had left."
    )

    a, b, c = st.columns(3)
    a.metric("Customers who left", f"{left.sum():,} of {len(df):,}")
    b.metric("Monthly billing lost", f"${lost:,.0f}", help=f"{lost / billed:.0%} of ${billed:,.0f} billed each month.")
    c.metric("Month-to-month share of leavers", f"{(df.loc[left, 'Contract'] == 'Month-to-month').mean():.0%}")

    st.header("The risk falls the longer people stay")
    st.caption(f"Share of customers who left. Groups under {data.MIN_GROUP_SIZE} customers are not shown.")
    theme.show(tenure_chart(df), "tenure")

    st.header("Where leaving concentrates")
    st.caption("The group that leaves least and the group that leaves most, for each attribute.")
    st.html(gaps_html(df))
