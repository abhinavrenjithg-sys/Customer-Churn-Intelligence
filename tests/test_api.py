"""Integration tests for the FastAPI service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app, limiter
from api.rate_limit import RateLimiter
from api.schemas import MAX_BATCH_SIZE


@pytest.fixture(autouse=True)
def fresh_rate_limit():
    limiter._hits.clear()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # context manager runs the startup lifespan (model load)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_request_id_propagated(client):
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert float(r.headers["X-Process-Time-Ms"]) >= 0


def test_model_info(client):
    body = client.get("/v1/model").json()
    assert body["model_type"] == "RandomForest"
    assert "tenure" in body["numerical_features"]
    assert body["test_metrics"]["roc_auc"] > 0.8


def test_predict_single(client, valid_customer):
    r = client.post("/v1/predict", json={"customer": valid_customer})
    assert r.status_code == 200
    pred = r.json()["prediction"]
    assert 0.0 <= pred["churn_probability"] <= 1.0
    assert pred["risk_category"] == "High Risk"  # new fiber, month-to-month, e-check
    assert pred["predicted_churn"] is True


def test_risk_ordering(client, valid_customer, loyal_customer):
    risky = client.post("/v1/predict", json={"customer": valid_customer}).json()["prediction"]
    loyal = client.post("/v1/predict", json={"customer": loyal_customer}).json()["prediction"]
    assert loyal["churn_probability"] < risky["churn_probability"]
    assert loyal["risk_category"] == "Low Risk"


def test_threshold_changes_label_not_probability(client, valid_customer):
    low = client.post("/v1/predict", json={"customer": valid_customer, "threshold": 0.0}).json()
    high = client.post("/v1/predict", json={"customer": valid_customer, "threshold": 1.0}).json()
    assert low["prediction"]["churn_probability"] == high["prediction"]["churn_probability"]
    assert low["prediction"]["predicted_churn"] is True
    assert high["prediction"]["predicted_churn"] is (high["prediction"]["churn_probability"] >= 1.0)


def test_batch_matches_single(client, valid_customer, loyal_customer):
    batch = client.post("/v1/predict/batch", json={"customers": [valid_customer, loyal_customer]}).json()
    assert batch["count"] == 2
    single = client.post("/v1/predict", json={"customer": loyal_customer}).json()["prediction"]
    assert batch["predictions"][1] == single


def test_explain(client, valid_customer):
    r = client.post("/v1/explain", json={"customer": valid_customer})
    assert r.status_code == 200
    body = r.json()
    assert body["top_risk_factors"], "expected at least one SHAP risk factor"
    assert "probability shift" in body["top_risk_factors"][0]["odds_impact"]
    assert body["summary"].startswith("The predicted churn probability")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Contract", "Three year"),  # not a valid category
        ("tenure", -1),  # negative
        ("MonthlyCharges", "abc"),  # wrong type
        ("SeniorCitizen", 2),  # out of range
    ],
)
def test_invalid_input_rejected(client, valid_customer, field, value):
    valid_customer[field] = value
    r = client.post("/v1/predict", json={"customer": valid_customer})
    assert r.status_code == 422


def test_missing_field_rejected(client, valid_customer):
    del valid_customer["Contract"]
    assert client.post("/v1/predict", json={"customer": valid_customer}).status_code == 422


def test_unknown_field_rejected(client, valid_customer):
    valid_customer["favourite_colour"] = "blue"
    assert client.post("/v1/predict", json={"customer": valid_customer}).status_code == 422


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_invalid_threshold_rejected(client, valid_customer, threshold):
    r = client.post("/v1/predict", json={"customer": valid_customer, "threshold": threshold})
    assert r.status_code == 422


def test_batch_limits(client, valid_customer):
    assert client.post("/v1/predict/batch", json={"customers": []}).status_code == 422
    too_many = [valid_customer] * (MAX_BATCH_SIZE + 1)
    assert client.post("/v1/predict/batch", json={"customers": too_many}).status_code == 422


def test_rate_limit_returns_429_but_health_stays_open(client):
    codes = [client.get("/v1/model").status_code for _ in range(limiter.limit + 1)]
    assert codes[:-1] == [200] * limiter.limit
    assert codes[-1] == 429
    blocked = client.get("/v1/model")
    assert int(blocked.headers["Retry-After"]) >= 1
    assert client.get("/health").status_code == 200


def test_rate_limiter_is_per_client_and_recovers():
    now = [0.0]
    rl = RateLimiter(limit=2, window=60, clock=lambda: now[0])
    assert [rl.retry_after("a") for _ in range(3)] == [0, 0, 60]
    assert rl.retry_after("b") == 0
    now[0] = 61
    assert rl.retry_after("a") == 0
    assert "b" not in rl._hits


def test_unavailable_when_model_missing(monkeypatch, tmp_path, valid_customer):
    import api.main as api_main

    monkeypatch.setattr(api_main, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(api_main.app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/v1/predict", json={"customer": valid_customer}).status_code == 503
