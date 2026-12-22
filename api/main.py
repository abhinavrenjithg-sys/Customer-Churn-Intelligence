"""FastAPI service exposing the churn model over HTTP.

Run locally:
    uvicorn api.main:app --reload --port 8000
Interactive docs: http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from api.rate_limit import RateLimiter
from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
)
from src.predict import DEFAULT_ARTIFACTS_DIR, ChurnPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("churn_api")

ARTIFACTS_DIR = Path(os.getenv("CHURN_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR)))
MODEL_PATH = ARTIFACTS_DIR / "best_model_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
API_VERSION = "1.1.0"

RATE_LIMIT_PER_MINUTE = int(os.getenv("CHURN_RATE_LIMIT_PER_MINUTE", "60"))

state: dict[str, Any] = {}
limiter = RateLimiter(RATE_LIMIT_PER_MINUTE)


def _load_metrics() -> dict[str, Any]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup instead of on every request."""
    try:
        state["predictor"] = ChurnPredictor(model_path=MODEL_PATH)
        metrics = _load_metrics()
        state["model_type"] = metrics.get("selected_model", type(state["predictor"].pipeline[-1]).__name__)
        state["model_version"] = f"{state['model_type'].lower()}-{API_VERSION}"
        state["test_metrics"] = {
            k: float(v) for k, v in metrics.get("test_metrics", {}).items() if isinstance(v, (int, float))
        }
        logger.info("Model loaded: %s", state["model_version"])
    except FileNotFoundError:
        logger.exception("Model artifact missing at %s; API will report unavailable", MODEL_PATH)
        state["predictor"] = None
    yield
    state.clear()


app = FastAPI(
    title="Customer Churn Intelligence API",
    version=API_VERSION,
    description="Real-time churn probability scoring with SHAP-based explanations.",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Attach a request ID and log latency for every call (useful for tracing in production)."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    start = time.perf_counter()
    client = request.client.host if request.client else "unknown"
    wait = limiter.retry_after(client) if request.url.path.startswith("/v1/") else 0
    if wait:
        response: Response = JSONResponse(
            {"detail": f"Too many requests. Try again in {wait} seconds."},
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(wait)},
        )
    else:
        response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%.1f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


def _predictor() -> ChurnPredictor:
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not loaded")
    return predictor


def _to_predictions(df: pd.DataFrame) -> list[Prediction]:
    return [
        Prediction(
            churn_probability=float(row.churn_probability),
            predicted_churn=bool(row.predicted_churn),
            risk_category=row.risk_category,
        )
        for row in df.itertuples(index=False)
    ]


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(response: Response) -> HealthResponse:
    """Liveness/readiness probe for load balancers."""
    loaded = state.get("predictor") is not None
    if not loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="ok" if loaded else "unavailable", model_loaded=loaded)


@app.get("/v1/model", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    predictor = _predictor()
    return ModelInfoResponse(
        model_version=state["model_version"],
        model_type=state["model_type"],
        numerical_features=list(predictor.feature_config.get("numerical_features", [])),
        categorical_features=list(predictor.feature_config.get("categorical_features", [])),
        test_metrics=state["test_metrics"],
    )


@app.post("/v1/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest) -> PredictResponse:
    """Score a single customer."""
    result = _predictor().predict(req.customer.model_dump(), threshold=req.threshold)
    return PredictResponse(
        prediction=_to_predictions(result)[0],
        threshold=req.threshold,
        model_version=state["model_version"],
    )


@app.post("/v1/predict/batch", response_model=BatchPredictResponse, tags=["predict"])
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    """Score up to 1,000 customers in one vectorized call."""
    records = [c.model_dump() for c in req.customers]
    result = _predictor().predict(records, threshold=req.threshold)
    preds = _to_predictions(result)
    return BatchPredictResponse(
        predictions=preds,
        count=len(preds),
        threshold=req.threshold,
        model_version=state["model_version"],
    )


@app.post("/v1/explain", response_model=ExplainResponse, tags=["predict"])
def explain(req: PredictRequest) -> ExplainResponse:
    """Score a single customer and return the top SHAP risk / protective factors."""
    out = _predictor().predict_single_with_explanation(req.customer.model_dump(), threshold=req.threshold)
    pred, expl = out["prediction"], out["explanation"]
    return ExplainResponse(
        prediction=Prediction(
            churn_probability=float(pred["churn_probability"]),
            predicted_churn=bool(pred["predicted_churn"]),
            risk_category=pred["risk_category"],
        ),
        threshold=req.threshold,
        top_risk_factors=expl["top_risk_factors"],
        top_protective_factors=expl["top_protective_factors"],
        summary=expl["plain_english_summary"],
        disclaimer=expl["disclaimer"],
        model_version=state["model_version"],
    )
