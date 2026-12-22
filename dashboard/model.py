"""Model: what it catches, what it misses, and how it was chosen."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from dashboard import data, theme

MODEL_NAMES = {
    "RandomForest": "Random forest (in use)",
    "LogisticRegression": "Logistic regression",
    "SVC": "Support vector machine",
    "DummyBaseline": "Always guess 'stays'",
}


def outcome_html(o: dict[str, int]) -> str:
    """Two bars on a shared scale: leavers caught or missed, stayers left alone or flagged by mistake."""
    rows = [
        ("Customers who left", (o["caught"], "caught"), (o["missed"], "missed")),
        ("Customers who stayed", (o["left_alone"], "left alone"), (o["false_alarms"], "false alarms")),
    ]
    longest = max(a[0] + b[0] for _, a, b in rows)
    return "".join(
        f'<div class="outcome"><p><b>{label}</b><span><b style="color:{theme.STAY}">{right[0]:,} {right[1]}</b>, '
        f'<b style="color:{theme.LEAVE}">{wrong[0]:,} {wrong[1]}</b></span></p>'
        f'<div><span style="width:{right[0] / longest * 100:.1f}%;background:{theme.STAY}"></span>'
        f'<span style="width:{wrong[0] / longest * 100:.1f}%;background:{theme.LEAVE};opacity:.45"></span></div></div>'
        for label, right, wrong in rows
    )


def calibration_chart(scores: pd.DataFrame) -> go.Figure:
    bands = pd.cut(scores["score"] * 100, range(0, 101, 10))
    g = scores.assign(score=scores["score"] * 100).groupby(bands, observed=True)
    points = g.agg(score=("score", "mean"), left=("left", "mean"), n=("left", "size"))
    points = points[points["n"] >= data.MIN_GROUP_SIZE]
    fig = go.Figure()
    fig.add_scatter(x=[0, 100], y=[0, 1], mode="lines", line={"color": theme.QUIET, "dash": "dot"}, hoverinfo="skip")
    fig.add_annotation(x=34, y=0.62, text="If scores were exact percentages", showarrow=False, font_color=theme.MUTED)
    fig.add_scatter(
        x=points["score"],
        y=points["left"],
        customdata=points["n"],
        mode="lines+markers",
        line={"color": theme.LEAVE, "width": 3},
        marker={"size": 9},
        hovertemplate="Average score %{x:.0f}<br>%{y:.0%} of %{customdata} left<extra></extra>",
    )
    fig.update_xaxes(title="Risk score", range=[0, 100])
    fig.update_yaxes(title="Actually left", range=[0, 1])
    return theme.style(fig, 380, percent_axis="y")


def curve_chart(x, y, x_title: str, y_title: str, baseline: tuple[list[float], list[float]]) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(
        x=baseline[0], y=baseline[1], mode="lines", line={"color": theme.QUIET, "dash": "dot"}, hoverinfo="skip"
    )
    fig.add_scatter(
        x=x,
        y=y,
        mode="lines",
        line={"color": theme.STAY, "width": 3},
        hovertemplate=f"{x_title} %{{x:.0%}}<br>{y_title} %{{y:.0%}}<extra></extra>",
    )
    fig.update_xaxes(title=x_title, range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title=y_title, range=[0, 1.02])
    return theme.style(fig, 360, percent_axis="y")


def importance_chart(imp: pd.DataFrame) -> go.Figure:
    top = imp.head(10).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top["importance"],
            y=top["label"],
            orientation="h",
            marker_color=theme.STAY,
            text=[f"{v:.0%}" for v in top["importance"]],
            textposition="outside",
            cliponaxis=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(bargap=0.35)
    fig = theme.style(fig, 420)
    fig.update_xaxes(visible=False, range=[0, top["importance"].max() * 1.2])
    fig.update_yaxes(showgrid=False, tickfont={"color": theme.INK})
    return fig


def render() -> None:
    scores = data.load_test_scores()
    metrics = data.load_metrics_and_summary()["test_metrics"]
    base = data.outcomes_at(scores, data.DEFAULT_CUTOFF / 100)
    leavers = base["caught"] + base["missed"]

    st.title(f"The model catches {base['caught'] / leavers:.0%} of customers who leave")
    theme.lede(
        f"Measured on <b>{len(scores):,} customers it never saw in training</b>, at the standard cut-off of "
        f"{data.DEFAULT_CUTOFF}. The cost is false alarms: about "
        f"<b>{base['false_alarms'] / (base['caught'] + base['false_alarms']):.0%}</b> of flagged customers would have stayed."
    )

    st.header("Choose who gets flagged")
    st.caption("A lower cut-off catches more leavers but calls more people who would have stayed.")
    cutoff = st.slider("Flag customers scoring at least", 10, 90, st.session_state.get("cutoff", 50), step=5)
    st.session_state["cutoff"] = cutoff
    o = data.outcomes_at(scores, cutoff / 100)
    st.html(outcome_html(o))
    flagged = o["caught"] + o["false_alarms"]
    a, b, c = st.columns(3)
    a.metric("Leavers caught (recall)", f"{o['caught'] / leavers:.0%}")
    b.metric("Flags that were right (precision)", f"{o['caught'] / flagged:.0%}" if flagged else "None flagged")
    c.metric("Customers to contact", f"{flagged:,} of {len(scores):,}")
    st.caption("Score a customer uses this cut-off too.")

    st.header("Behind the numbers")
    relies, exact, curves, compared = st.tabs(
        ["What it relies on", "Score vs reality", "Ranking curves", "Models compared"]
    )
    with relies:
        st.write("Share of the model's decisions that rest on each detail. This shows association, not cause.")
        theme.show(importance_chart(data.load_importance()), "importance")
    with exact:
        st.write(
            "Scores run higher than real leaving rates because the model is tuned to catch leavers. "
            "Use them to rank customers, not as a percentage chance."
        )
        theme.show(calibration_chart(scores), "calibration")
    with curves:
        fpr, tpr, _ = roc_curve(scores["left"], scores["score"])
        precision, recall, _ = precision_recall_curve(scores["left"], scores["score"])
        share = float(scores["left"].mean())
        a, b = st.columns(2, gap="large")
        with a:
            st.subheader(f"ROC curve, area {metrics['roc_auc']:.3f}")
            theme.show(curve_chart(fpr, tpr, "False alarm rate", "Leavers caught", ([0, 1], [0, 1])), "roc")
        with b:
            st.subheader(f"Precision-recall, area {metrics['pr_auc']:.3f}")
            theme.show(curve_chart(recall, precision, "Leavers caught", "Flags right", ([0, 1], [share, share])), "pr")
        st.caption("The dotted line is what random guessing would achieve.")
    with compared:
        cv = data.load_cv_results()
        table = pd.DataFrame(
            {
                "Model": cv["model"].map(lambda m: MODEL_NAMES.get(m, m)),
                "ROC-AUC": [
                    f"{m:.3f} ± {s:.3f}" for m, s in zip(cv["test_roc_auc_mean"], cv["test_roc_auc_std"], strict=True)
                ],
                "PR-AUC": cv["test_pr_auc_mean"].map("{:.3f}".format),
                "Recall": cv["test_recall_mean"].map("{:.0%}".format),
                "Precision": cv["test_precision_mean"].map("{:.0%}".format),
            }
        )
        st.write(
            "Average over five training folds. Random forest and logistic regression are effectively tied; "
            "random forest had the slightly higher ROC-AUC."
        )
        st.dataframe(table, hide_index=True, width="stretch")
