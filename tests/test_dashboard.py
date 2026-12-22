"""Dashboard tests: every page renders, and the calculations behind it are right."""

from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data
from dashboard.score import PRESETS, compare_changes, to_record


def run_page(name: str) -> AppTest:
    return AppTest.from_string(f"from dashboard import {name}\n{name}.render()", default_timeout=120).run()


@pytest.mark.parametrize("page", ["overview", "segments", "score", "model", "about"])
def test_page_renders(page):
    at = run_page(page)
    assert not at.exception
    assert at.title


def test_app_entrypoint_runs():
    assert not AppTest.from_file("../app.py", default_timeout=120).run().exception


@pytest.mark.parametrize("preset", list(PRESETS))
def test_score_presets_load(preset):
    at = run_page("score")
    next(b for b in at.button if b.label == preset).click().run()
    assert not at.exception
    assert at.session_state["in_tenure"] == PRESETS[preset]["tenure"]


def test_segments_handles_no_matches():
    at = run_page("segments")
    at.multiselect[0].select("Two year")
    at.multiselect[1].select("Fiber optic")
    at.multiselect[2].select("Mailed check")
    at.slider[0].set_value((0, 0)).run()
    assert not at.exception
    assert "No customers match" in at.info[0].value


def test_cutoff_changes_outcomes():
    at = run_page("model")
    before = at.metric[0].value
    at.slider[0].set_value(80).run()
    assert not at.exception
    assert at.metric[0].value != before


def test_outcomes_match_recorded_confusion_matrix():
    recorded = data.load_metrics_and_summary()["test_metrics"]["confusion_matrix"]
    assert data.outcomes_at(data.load_test_scores(), 0.5) == {
        "caught": recorded["true_positives"],
        "missed": recorded["false_negatives"],
        "false_alarms": recorded["false_positives"],
        "left_alone": recorded["true_negatives"],
    }


def test_dependent_fields_stay_consistent():
    form = {**PRESETS["New, on fiber"], "InternetService": "No", "PhoneService": False}
    record = to_record(form)
    assert record["TechSupport"] == record["StreamingTV"] == "No internet service"
    assert record["MultipleLines"] == "No phone service"


def test_compare_changes_only_returns_improvements():
    record = to_record(PRESETS["New, on fiber"])
    base = float(data.get_predictor().predict(record)["churn_probability"].iloc[0])
    changes = compare_changes(record, base)
    assert changes
    assert all(new <= base - 0.01 for _, new in changes)
    assert changes == sorted(changes, key=lambda c: c[1])


def test_observed_rate_uses_closest_scores():
    scores = pd.DataFrame({"score": [0.1, 0.2, 0.8, 0.9], "left": [False, False, True, True]})
    assert data.observed_rate_near(scores, 0.85, neighbours=2) == 1.0
    assert data.observed_rate_near(scores, 0.15, neighbours=2) == 0.0
