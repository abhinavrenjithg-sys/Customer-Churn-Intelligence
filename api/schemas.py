"""Request / response schemas for the churn prediction API.

Every categorical field is restricted to the exact values seen in training, so invalid
input is rejected with HTTP 422 instead of silently producing a meaningless score.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InternetDependent = Literal["Yes", "No", "No internet service"]

MAX_BATCH_SIZE = 1000


class CustomerFeatures(BaseModel):
    """Attributes of one subscriber, matching the IBM Telco schema."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.5,
                "TotalCharges": 191.0,
            }
        },
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=600, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetDependent
    OnlineBackup: InternetDependent
    DeviceProtection: InternetDependent
    TechSupport: InternetDependent
    StreamingTV: InternetDependent
    StreamingMovies: InternetDependent
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=10_000)
    TotalCharges: float = Field(ge=0, le=1_000_000)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer: CustomerFeatures
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Decision threshold for the churn label")


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customers: list[CustomerFeatures] = Field(min_length=1, max_length=MAX_BATCH_SIZE)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class Prediction(BaseModel):
    churn_probability: float = Field(ge=0.0, le=1.0)
    predicted_churn: bool
    risk_category: Literal["High Risk", "Medium Risk", "Low Risk"]


class PredictResponse(BaseModel):
    prediction: Prediction
    threshold: float
    model_version: str


class BatchPredictResponse(BaseModel):
    predictions: list[Prediction]
    count: int
    threshold: float
    model_version: str


class Factor(BaseModel):
    feature: str
    contribution: float
    odds_impact: str


class ExplainResponse(BaseModel):
    prediction: Prediction
    threshold: float
    top_risk_factors: list[Factor]
    top_protective_factors: list[Factor]
    summary: str
    disclaimer: str
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_version: str
    model_type: str
    numerical_features: list[str]
    categorical_features: list[str]
    test_metrics: dict[str, float]
