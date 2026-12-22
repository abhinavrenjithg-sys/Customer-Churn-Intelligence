"""Explainability module for global and local customer churn risk drivers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.preprocessing import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, get_feature_names_from_preprocessor

logger = logging.getLogger(__name__)

# Single source of truth for risk bands (used by the predictor, API and dashboard).
HIGH_RISK_THRESHOLD = 0.60
MEDIUM_RISK_THRESHOLD = 0.35


def classify_risk(probability: float) -> str:
    """Maps a churn probability to a business risk band."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    if probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium Risk"
    return "Low Risk"


def _original_feature(encoded_name: str) -> str:
    """Maps an encoded column (e.g. ``cat__Contract_Month-to-month``) back to its source column (``Contract``)."""
    name = encoded_name.replace("cat__", "").replace("num__", "")
    if name in NUMERICAL_FEATURES:
        return name
    for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        if name.startswith(f"{col}_"):
            return col
    return name


def _aggregate_contributions(
    feature_names: list[str], contributions: np.ndarray, customer_df: pd.DataFrame
) -> pd.DataFrame:
    """Sums one-hot contributions per original feature and labels each with the customer's actual value.

    Without this, a single categorical field shows up several times (e.g. ``MultipleLines_Yes`` and
    ``MultipleLines_No`` both listed as protective), which is confusing to a business reader.
    """
    frame = pd.DataFrame({"original": [_original_feature(f) for f in feature_names], "contribution": contributions})
    grouped = frame.groupby("original", sort=False)["contribution"].sum().reset_index()

    def label(col: str) -> str:
        if col not in customer_df.columns:
            return col
        value = customer_df[col].iloc[0]
        if isinstance(value, (float, np.floating)):
            value = f"{value:g}"
        return f"{col}: {value}"

    grouped["feature"] = grouped["original"].map(label)
    return grouped


COLOR_CHURN = "#E11D48"  # Rose / Crimson (Increases churn risk)
COLOR_RETAINED = "#2563EB"  # Royal Blue (Protective against churn)
FIG_DPI = 300

CAUSALITY_DISCLAIMER = (
    "Disclaimer: These feature associations represent statistical correlations identified "
    "by the machine learning model, not confirmed causal mechanisms. A high feature weight indicates "
    "strong predictive association in historical subscriber data, but does not guarantee that altering "
    "this attribute will independently prevent churn for an individual subscriber."
)


def extract_global_feature_importance(
    pipeline: Pipeline,
    feature_names: list[str] | None = None,
) -> pd.DataFrame:
    """Extracts model-native global feature importance or coefficients from a fitted pipeline.

    For Logistic Regression: Returns coefficients, odds ratios (exp(beta)), and direction.
    For Tree/Forest/Boosting: Returns feature importances (normalized sum to 1.0).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ['feature', 'importance', 'direction', 'odds_ratio' (if linear)]
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]

    if feature_names is None:
        feature_names = get_feature_names_from_preprocessor(preprocessor)

    # 1. Linear Model (e.g. LogisticRegression)
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        odds_ratios = np.exp(coefs)
        directions = ["Increases Churn Risk" if c > 0 else "Protective (Reduces Churn)" for c in coefs]
        df_imp = pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": coefs,
                "importance": np.abs(coefs),
                "odds_ratio": odds_ratios,
                "direction": directions,
            }
        ).sort_values(by="importance", ascending=False)
        return df_imp

    # 2. Tree-based Model (e.g. RandomForest, XGBoost)
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        df_imp = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importances,
                "direction": ["Non-linear association" for _ in importances],
            }
        ).sort_values(by="importance", ascending=False)
        return df_imp

    else:
        logger.warning("Model does not expose native coef_ or feature_importances_.")
        return pd.DataFrame({"feature": feature_names, "importance": np.zeros(len(feature_names))})


def compute_permutation_importance(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series | np.ndarray,
    scoring: str = "roc_auc",
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Computes model-agnostic permutation importance on validation or test features."""
    logger.info("Computing permutation importance with scoring=%s ...", scoring)
    result = permutation_importance(
        pipeline,
        X_val,
        y_val,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    df_perm = pd.DataFrame(
        {
            "feature": X_val.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values(by="importance_mean", ascending=False)

    return df_perm


def plot_global_feature_importance(
    importance_df: pd.DataFrame,
    output_path: Path | str,
    top_n: int = 15,
    title: str = "Top Predictive Features (Global Association)",
) -> Path:
    """Renders and saves a horizontal bar chart of top predictive features."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    top_df = importance_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=FIG_DPI)

    # Clean feature names for display
    clean_names = [f.replace("cat__", "").replace("num__", "") for f in top_df["feature"]]

    if "coefficient" in top_df.columns:
        colors = [COLOR_CHURN if c > 0 else COLOR_RETAINED for c in top_df["coefficient"]]
        ax.barh(clean_names, top_df["coefficient"], color=colors, height=0.6, alpha=0.88)
        ax.set_xlabel("Logistic Regression Coefficient (Positive = Higher Churn Odds)", fontweight="bold")
        ax.axvline(x=0, color="#64748B", linestyle="--", lw=1.2)
    else:
        ax.barh(clean_names, top_df["importance"], color="#6366F1", height=0.6, alpha=0.88)
        ax.set_xlabel("Relative Importance Score", fontweight="bold")

    ax.set_title(title, pad=15, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def explain_local_customer_prediction(
    pipeline: Pipeline,
    customer_df: pd.DataFrame,
    feature_names: list[str] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Generates a localized feature contribution breakdown for an individual customer profile.

    Parameters
    ----------
    pipeline : Pipeline
        Trained end-to-end pipeline.
    customer_df : pd.DataFrame
        Single-row DataFrame representing the customer.
    top_k : int
        Number of top risk and protective factors to extract.

    Returns
    -------
    Dict[str, Any]
        Structured explanation payload with contribution scores and plain-English narrative.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]

    if feature_names is None:
        feature_names = get_feature_names_from_preprocessor(preprocessor)

    # Transform single customer
    transformed_x = preprocessor.transform(customer_df)
    if hasattr(transformed_x, "toarray"):
        transformed_x = transformed_x.toarray()
    transformed_x = transformed_x.flatten()

    prob_churn = float(pipeline.predict_proba(customer_df)[0, 1])

    risk_factors: list[dict[str, Any]] = []
    protective_factors: list[dict[str, Any]] = []

    contributions: np.ndarray | None = None
    impact_unit = ""

    if hasattr(model, "coef_"):
        contributions = transformed_x * model.coef_[0]
        impact_unit = "log-odds"
    elif hasattr(model, "feature_importances_"):
        try:
            import shap

            shap_raw = shap.TreeExplainer(model).shap_values(transformed_x.reshape(1, -1))
            # shap returns a list (older versions), a 3D array (n, features, classes) or a 2D array
            if isinstance(shap_raw, list):
                contributions = np.asarray(shap_raw[1])[0]
            elif isinstance(shap_raw, np.ndarray) and shap_raw.ndim == 3:
                contributions = shap_raw[0, :, 1]
            elif isinstance(shap_raw, np.ndarray) and shap_raw.ndim == 2:
                contributions = shap_raw[0]
            else:
                contributions = np.asarray(shap_raw).flatten()
            impact_unit = "probability"
        except Exception as exc:  # noqa: BLE001 - any SHAP failure falls back to global importances
            logger.warning("TreeSHAP calculation failed, falling back to top global importance: %s", exc)
            importances = model.feature_importances_
            for idx in np.argsort(importances)[::-1][:top_k]:
                risk_factors.append(
                    {
                        "feature": _original_feature(feature_names[idx]),
                        "contribution": round(float(importances[idx]), 3),
                        "odds_impact": "High global impact",
                    }
                )

    if contributions is not None:
        agg = _aggregate_contributions(list(feature_names), np.asarray(contributions, dtype=float), customer_df)
        agg = agg[np.abs(agg["contribution"]) >= 1e-3]  # hide noise below 0.1%

        def describe(value: float) -> str:
            if impact_unit == "probability":
                return f"{value * 100:+.1f}% probability shift"
            return f"{value:+.2f} log-odds"

        for _, row in agg[agg["contribution"] > 0].nlargest(top_k, "contribution").iterrows():
            risk_factors.append(
                {
                    "feature": row["feature"],
                    "contribution": round(float(row["contribution"]), 3),
                    "odds_impact": describe(row["contribution"]),
                }
            )
        for _, row in agg[agg["contribution"] < 0].nsmallest(top_k, "contribution").iterrows():
            protective_factors.append(
                {
                    "feature": row["feature"],
                    "contribution": round(float(row["contribution"]), 3),
                    "odds_impact": describe(row["contribution"]),
                }
            )

    # Generate plain-English synthesis
    narrative_lines: list[str] = [
        f"The predicted churn probability is {prob_churn * 100:.1f}%.",
    ]

    if risk_factors:
        top_risks = ", ".join([rf["feature"] for rf in risk_factors[:3]])
        narrative_lines.append(f"Primary factors associated with churn risk: {top_risks}.")
    if protective_factors:
        top_prots = ", ".join([pf["feature"] for pf in protective_factors[:3]])
        narrative_lines.append(f"Strongest retention indicators: {top_prots}.")

    return {
        "churn_probability": round(prob_churn, 4),
        "risk_level": classify_risk(prob_churn),
        "top_risk_factors": risk_factors,
        "top_protective_factors": protective_factors,
        "plain_english_summary": " ".join(narrative_lines),
        "disclaimer": CAUSALITY_DISCLAIMER,
    }
