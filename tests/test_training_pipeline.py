"""End-to-end smoke test of the training workflow on a small stratified sample.

Writes all artifacts to a temporary directory, so the committed model is never touched.
"""

from __future__ import annotations

import json

import joblib
import matplotlib
import pytest

matplotlib.use("Agg")

from src.data_loader import load_raw_data
from src.train import train_and_evaluate


@pytest.fixture(scope="module")
def training_run(tmp_path_factory):
    df, _ = load_raw_data()
    sample = df.groupby("Churn", group_keys=False).sample(frac=0.08, random_state=0)
    art_dir = tmp_path_factory.mktemp("artifacts")
    fig_dir = tmp_path_factory.mktemp("figures")
    summary = train_and_evaluate(sample, artifacts_dir=art_dir, figures_dir=fig_dir)
    return summary, art_dir, fig_dir


def test_training_produces_artifacts(training_run):
    _, art_dir, fig_dir = training_run
    for name in ["best_model_pipeline.joblib", "model_metrics.json", "cv_results.csv", "feature_config.json"]:
        assert (art_dir / name).exists(), name
    assert list(fig_dir.glob("*.png")), "expected evaluation figures"


def test_training_metrics_are_sane(training_run):
    summary, art_dir, _ = training_run
    metrics = json.loads((art_dir / "model_metrics.json").read_text())
    assert metrics["selected_model"] == summary["selected_model"]
    assert 0.5 < metrics["test_metrics"]["roc_auc"] <= 1.0
    # selected model must beat the dummy baseline in cross-validation
    cv = {row["model"]: row["test_roc_auc_mean"] for row in metrics["cross_validation_results"]}
    assert cv[metrics["selected_model"]] > cv["DummyBaseline"]


def test_saved_paths_are_portable(training_run):
    _, art_dir, _ = training_run
    text = (art_dir / "model_metrics.json").read_text()
    assert "C:\\\\" not in text and "/home/" not in text and "/Users/" not in text


def test_trained_pipeline_reloads_and_predicts(training_run):
    _, art_dir, _ = training_run
    pipeline = joblib.load(art_dir / "best_model_pipeline.joblib")
    df, _ = load_raw_data()
    probs = pipeline.predict_proba(df.drop(columns=["Churn"]).head(5))[:, 1]
    assert ((probs >= 0) & (probs <= 1)).all()
