import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest

from src.artifact_loader import load_model_assets
from src.config import (
    DATA_PATH,
    METADATA_PATH,
    PIPELINE_PATH,
    RAW_FEATURES_PATH,
    SAMPLE_PROFILES,
    TARGET_COLUMN,
)
from src.prediction_service import predict_churn_batch, predict_churn_profile


@pytest.fixture(scope="module")
def assets():
    return load_model_assets()


def test_artifacts_exist():
    for path in [PIPELINE_PATH, RAW_FEATURES_PATH, METADATA_PATH]:
        assert os.path.exists(path), f"Thiếu artifact: {path}"


def test_metadata_records_versions_and_metrics(assets):
    metadata = assets.metadata

    assert metadata["target"] == "Churn"
    assert metadata["python_version"]
    assert metadata["sklearn_version"]
    assert 0.5 < metadata["metrics"]["roc_auc"] <= 1.0
    assert metadata["dataset"]["rows"] > 5000
    assert 0 < metadata["dataset"]["churn_rate"] < 1


def test_feature_contract_matches_training(assets):
    assert len(assets.raw_feature_names) == 19
    assert assets.raw_feature_names[0] == "gender"
    assert "tenure" in assets.raw_feature_names
    assert "Contract" in assets.raw_feature_names
    assert TARGET_COLUMN not in assets.raw_feature_names


def test_pipeline_is_fitted_and_predicts_probabilities(assets):
    record = SAMPLE_PROFILES["Khách hàng nguy cơ cao"]
    input_df = pd.DataFrame([record], columns=assets.raw_feature_names)

    probabilities = assets.pipeline.predict_proba(input_df)
    assert probabilities.shape == (1, 2)
    assert np.isclose(probabilities.sum(), 1.0, atol=1e-6)
    assert 0 <= probabilities[0, 1] <= 1


def test_high_risk_profile_scores_higher_than_loyal_profile(assets):
    loyal = predict_churn_profile(SAMPLE_PROFILES["Khách hàng trung thành"], assets)
    risky = predict_churn_profile(SAMPLE_PROFILES["Khách hàng nguy cơ cao"], assets)

    assert risky.churn_probability > loyal.churn_probability
    assert risky.risk_band == "Cao"


def test_single_prediction_returns_explanation_and_recommendations(assets):
    result = predict_churn_profile(SAMPLE_PROFILES["Khách hàng nguy cơ cao"], assets)

    assert 0 <= result.churn_probability <= 1
    assert result.risk_band in {"Cao", "Trung bình", "Thấp"}
    assert result.recommendations
    assert 0 < len(result.top_risk_factors) <= 8
    assert {"feature", "label", "contribution", "direction"} <= set(result.top_risk_factors[0])


def test_batch_prediction_summary_is_consistent(assets):
    records = list(SAMPLE_PROFILES.values())
    result = predict_churn_batch(records, assets)

    assert result.count == len(records)
    assert len(result.predictions) == len(records)
    assert result.churn_count == sum(1 for item in result.predictions if item["will_churn"])
    assert 0 <= result.churn_rate <= 1
    assert 0 <= result.average_probability <= 1


def test_pipeline_handles_missing_numeric_values(assets):
    # Dự đoán đơn check chặt nên không nhận NaN, nhưng pipeline vẫn phải điền được giá trị
    # thiếu vì file CSV batch hoàn toàn có thể có ô trống.
    record = SAMPLE_PROFILES["Khách hàng trung bình"].copy()
    record["TotalCharges"] = np.nan

    input_df = pd.DataFrame([record], columns=assets.raw_feature_names)
    probability = assets.pipeline.predict_proba(input_df)[0, 1]

    assert 0 <= probability <= 1


def test_training_data_churn_rate_is_in_expected_range():
    df = pd.read_csv(DATA_PATH)
    churn_rate = (df[TARGET_COLUMN] == "Yes").mean()
    assert 0.20 < churn_rate < 0.35


def test_metadata_file_is_valid_json():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    assert metadata["final_model_name"] in {
        "Logistic Regression",
        "Random Forest",
        "Hist Gradient Boosting",
    }
    assert metadata["decision_threshold"] > 0
