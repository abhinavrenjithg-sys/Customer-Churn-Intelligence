"""Segments: filter to a group of customers and see how it compares."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard import data, theme

BREAKDOWNS = {
    "Contract": "Contract",
    "Payment method": "PaymentMethod",
    "Internet service": "InternetService",
    "Tech support": "TechSupport",
    "Online security": "OnlineSecurity",
    "Months as a customer": "Months as a customer",
    "Monthly bill": "Monthly bill",
}
ORDERED = {"Months as a customer", "Monthly bill"}


def rate_chart(rates, overall: float, ordered: bool) -> go.Figure:
    rates = rates.iloc[::-1] if ordered else rates.sort_values("rate")
    fig = go.Figure(
        go.Bar(
            x=rates["rate"],
            y=[
                f"{g}<br><span style='color:{theme.MUTED};font-size:12px'>{n:,} customers</span>"
                for g, n in zip(rates["group"], rates["customers"], strict=True)
            ],
            orientation="h",
            marker_color=[theme.LEAVE if r > overall else theme.STAY for r in rates["rate"]],
            text=[f"<b>{r:.0%}</b>" for r in rates["rate"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{text} left<extra></extra>",
        )
    )
    fig.add_vline(x=overall, line={"color": theme.INK, "width": 1.5, "dash": "dot"})
    fig.add_annotation(
        x=overall, y=1, yref="paper", yanchor="bottom", text=f"All customers {overall:.0%}", showarrow=False
    )
    fig.update_xaxes(range=[0, max(rates["rate"].max(), overall) * 1.2])
    fig.update_yaxes(type="category")
    fig = theme.style(fig, 90 + 52 * len(rates), percent_axis="x")
    fig.update_layout(margin_t=36, bargap=0.35)
    fig.update_yaxes(showgrid=False, tickfont={"color": theme.INK})
    return fig


def render() -> None:
    df = data.load_customers()
    overall = df["left"].mean()

    st.title("Compare customer segments")
    theme.lede("Pick a group to see how often it leaves compared with everyone. Leave a filter empty to include all.")

    c1, c2, c3, c4 = st.columns(4)
    filters = {
        "Contract": c1.multiselect("Contract", sorted(df["Contract"].unique()), placeholder="All contracts"),
        "InternetService": c2.multiselect(
            "Internet service", sorted(df["InternetService"].unique()), placeholder="All services"
        ),
        "PaymentMethod": c3.multiselect(
            "Payment method", sorted(df["PaymentMethod"].unique()), placeholder="All methods"
        ),
    }
    months = c4.slider("Months as a customer", 0, 72, (0, 72))

    chosen = df[df["tenure"].between(*months)]
    for col, values in filters.items():
        if values:
            chosen = chosen[chosen[col].isin(values)]

    if chosen.empty:
        st.info("No customers match these filters. Remove one or widen the months range.")
        return

    rate = chosen["left"].mean()
    gap = (rate - overall) * 100
    a, b, c = st.columns(3)
    a.metric("Customers in this segment", f"{len(chosen):,}")
    b.metric(
        "Left",
        f"{rate:.1%}",
        delta=None if len(chosen) == len(df) else f"{gap:+.1f} points vs all customers",
        delta_color="inverse",
    )
    c.metric("Monthly billing lost", f"${chosen.loc[chosen['left'], 'MonthlyCharges'].sum():,.0f}")
    if len(chosen) < data.MIN_GROUP_SIZE:
        st.warning(f"Only {len(chosen)} customers match, so these rates can swing a lot by chance.")

    st.header("Break it down")
    by = st.selectbox("Show share who left by", list(BREAKDOWNS), width=280)
    theme.show(rate_chart(data.rate_by(chosen, BREAKDOWNS[by]), overall, by in ORDERED), "breakdown")

    with st.expander(f"Customer records ({len(chosen):,})"):
        table = chosen.drop(columns=["left", "Months as a customer", "Monthly bill"])
        st.dataframe(table.head(200), width="stretch", hide_index=True)
        st.caption("Showing up to 200 rows. The download has all of them.")
        st.download_button("Download CSV", table.to_csv(index=False), "churn_segment.csv", "text/csv")
