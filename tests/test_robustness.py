"""Edge-case and regression tests for the inference engine."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.data_loader import load_raw_data
from src.explain import HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD, classify_risk
from src.predict import ChurnPredictor
from src.preprocessing import split_data


@pytest.fixture(scope="module")
def predictor():
    return ChurnPredictor()


@pytest.mark.parametrize(
    ("prob", "expected"),
    [
        (0.0, "Low Risk"),
        (MEDIUM_RISK_THRESHOLD - 1e-9, "Low Risk"),
        (MEDIUM_RISK_THRESHOLD, "Medium Risk"),
        (HIGH_RISK_THRESHOLD - 1e-9, "Medium Risk"),
        (HIGH_RISK_THRESHOLD, "High Risk"),
        (1.0, "High Risk"),
    ],
)
def test_classify_risk_boundaries(prob, expected):
    assert classify_risk(prob) == expected


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_predict_rejects_bad_threshold(predictor, valid_customer, bad):
    with pytest.raises(ValueError, match="threshold"):
        predictor.predict(valid_customer, threshold=bad)


def test_empty_input_rejected(predictor):
    with pytest.raises(ValueError, match="no records"):
        predictor.predict([])


def test_none_categoricals_become_missing_not_nan_string(predictor, valid_customer):
    valid_customer["gender"] = None
    valid_customer["Contract"] = np.nan
    prepared = predictor.validate_and_prepare(valid_customer)
    assert prepared.loc[0, "gender"] == "Missing"
    assert prepared.loc[0, "Contract"] == "Missing"


def test_blank_and_string_numerics_coerced(predictor, valid_customer):
    valid_customer["TotalCharges"] = " "
    valid_customer["MonthlyCharges"] = "70.5"
    prepared = predictor.validate_and_prepare(valid_customer)
    assert prepared.loc[0, "TotalCharges"] == 0.0
    assert prepared.loc[0, "MonthlyCharges"] == 70.5


def test_prediction_is_deterministic(predictor, valid_customer):
    a = predictor.predict(valid_customer)
    b = predictor.predict(valid_customer)
    assert a.equals(b)


def test_model_quality_regression_guard(predictor):
    """Fails CI if a retrained model drops below the documented held-out ROC-AUC."""
    df, _ = load_raw_data()
    _, X_test, _, y_test = split_data(df, test_size=0.20, random_state=42)
    probs = predictor.predict(X_test)["churn_probability"].to_numpy()
    assert roc_auc_score(y_test, probs) >= 0.82


def test_explanation_lists_each_feature_once_with_customer_value(predictor, valid_customer):
    expl = predictor.predict_single_with_explanation(valid_customer)["explanation"]
    factors = expl["top_risk_factors"] + expl["top_protective_factors"]
    columns = [f["feature"].split(":")[0] for f in factors]
    assert len(columns) == len(set(columns)), f"duplicate features in explanation: {columns}"
    assert "Contract: Month-to-month" in [f["feature"] for f in expl["top_risk_factors"]]


def test_inference_is_single_threaded(predictor):
    assert predictor.pipeline.steps[-1][1].n_jobs == 1


def test_senior_citizen_reaches_the_model(predictor, valid_customer):
    """Regression: 0/1 was sent as text, which the encoder silently ignored."""
    scores = [predictor.predict({**valid_customer, "SeniorCitizen": v}).loc[0, "churn_probability"] for v in (0, 1)]
    assert scores[0] != scores[1]


def test_served_scores_match_the_trained_pipeline(predictor):
    """The inference engine must give exactly what the raw pipeline gives (no training/serving skew)."""
    df, _ = load_raw_data()
    _, X_test, _, _ = split_data(df, test_size=0.20, random_state=42)
    served = predictor.predict(X_test)["churn_probability"].to_numpy()
    np.testing.assert_allclose(served, predictor.pipeline.predict_proba(X_test)[:, 1], atol=1e-4)
