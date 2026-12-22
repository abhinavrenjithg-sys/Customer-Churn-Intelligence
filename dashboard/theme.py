"""Colours, chart styling and the small amount of CSS that Streamlit's theme cannot express."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Two colours carry meaning on every page: red is leaving, teal is staying.
LEAVE = "#C43D32"
STAY = "#0B6B6B"
MIDDLE = "#B9770E"
INK = "#16263A"
MUTED = "#536475"
RULE = "#D8E1E4"
QUIET = "#A9B9C0"

RISK_COLOURS = {"High Risk": LEAVE, "Medium Risk": MIDDLE, "Low Risk": STAY}

CSS = f"""
<style>
.block-container {{ max-width: 1120px; padding-top: 5.5rem; padding-bottom: 4rem; }}
h1 {{ letter-spacing: -0.025em; line-height: 1.1; text-wrap: balance; }}
h2 {{ letter-spacing: -0.015em; padding-top: 1.75rem; }}
.lede {{ font-size: 1.15rem; line-height: 1.55; color: {MUTED}; max-width: 44rem; margin: 0 0 1.25rem; }}
.lede b {{ color: {INK}; font-weight: 650; }}
[data-testid="stMetricValue"] {{ font-weight: 650; letter-spacing: -0.02em; }}

.score-line {{ display: flex; align-items: baseline; gap: .75rem; flex-wrap: wrap; }}
.score-line .num {{ font-size: 4.25rem; font-weight: 750; line-height: 1; letter-spacing: -0.04em; }}
.score-line .band {{ font-size: 1.35rem; font-weight: 650; }}
.scale {{ position: relative; height: 12px; margin: 1.5rem 0 2rem; display: flex; gap: 2px; }}
.scale span {{ height: 100%; opacity: .28; }}
.scale span.on {{ opacity: 1; }}
.scale i {{ position: absolute; top: -7px; width: 4px; height: 26px; margin-left: -2px; background: {INK};
  box-shadow: 0 0 0 2px #fff; }}
.scale em {{ position: absolute; top: 20px; font-style: normal; font-size: .8rem; color: {MUTED};
  transform: translateX(-50%); white-space: nowrap; }}

.rows {{ width: 100%; border-collapse: collapse; margin: .25rem 0 1rem; }}
.rows td {{ padding: .55rem 0; border: 0; border-bottom: 1px solid {RULE}; vertical-align: middle; }}
.rows td:last-child {{ text-align: right; font-weight: 650; white-space: nowrap; width: 4.5rem; }}
.rows small {{ display: block; color: {MUTED}; font-size: .85rem; }}
.rows .bar {{ width: 36%; padding: 0 .75rem; }}
.rows .bar div {{ position: relative; height: 10px; background: linear-gradient({QUIET}, {QUIET}) center / 1px 100% no-repeat; }}
.rows .bar b {{ position: absolute; top: 0; height: 100%; }}

.gaps {{ margin: .5rem 0 1rem; }}
.gap-row {{ display: grid; grid-template-columns: 9.5rem 1fr; align-items: center; padding: .7rem 0;
  border-bottom: 1px solid {RULE}; }}
.gap-row > b {{ font-weight: 650; }}
.gap-track {{ position: relative; height: 12px; margin: 0 .5rem; }}
.gap-track::before {{ content: ""; position: absolute; inset: 5px 0 auto; height: 2px; background: {RULE}; }}
.gap-track i {{ position: absolute; top: 4px; height: 4px; background: {QUIET}; }}
.gap-track u {{ position: absolute; top: -1px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%; }}
.gap-ends {{ display: flex; justify-content: space-between; gap: 1rem; margin: 0 .5rem .4rem; font-size: .92rem; font-weight: 600; }}

.outcome {{ margin: 0 0 1.25rem; }}
.outcome p {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0 1rem; margin: 0 0 .4rem; }}
.outcome p b {{ font-weight: 650; }}
.outcome div {{ display: flex; gap: 2px; height: 34px; }}
.outcome div span {{ min-width: 2px; }}
@media (max-width: 640px) {{
  .block-container {{ padding-top: 4.5rem; }}
  .stMainBlockContainer h1 {{ font-size: 2rem; }}
  .gap-row {{ grid-template-columns: 1fr; gap: .4rem; }}
  .rows .bar {{ width: 30%; padding: 0 .4rem; }}
}}
</style>
"""


def apply() -> None:
    st.html(CSS)


def lede(text: str) -> None:
    st.html(f'<p class="lede">{text}</p>')


def style(fig: go.Figure, height: int, *, percent_axis: str | None = None) -> go.Figure:
    """Applies the shared chart look: no box, light gridlines, readable labels."""
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 16, "t": 16, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Schibsted Grotesk, sans-serif", "size": 14, "color": INK},
        hoverlabel={"bgcolor": "#fff", "bordercolor": RULE, "font": {"family": "Schibsted Grotesk, sans-serif"}},
        showlegend=False,
        dragmode=False,
    )
    axis = {"gridcolor": RULE, "zeroline": False, "automargin": True, "tickfont": {"color": MUTED}, "fixedrange": True}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis, ticks="outside", ticklen=8, tickcolor="rgba(0,0,0,0)")
    if percent_axis == "x":
        fig.update_xaxes(tickformat=".0%")
    elif percent_axis == "y":
        fig.update_yaxes(tickformat=".0%")
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})
