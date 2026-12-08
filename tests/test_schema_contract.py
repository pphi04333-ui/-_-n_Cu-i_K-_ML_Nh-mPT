import pandas as pd
import pytest

from api.schemas import ChurnProfileRequest
from src.artifact_loader import load_model_assets
from src.config import (
    BOOLEAN_FEATURES,
    CATEGORICAL_OPTIONS,
    DEFAULT_VALUES,
    NUMERIC_RANGES,
    OPTION_LABELS,
    SAMPLE_PROFILES,
)
from src.validators import validate_input_dataframe


@pytest.fixture(scope="module")
def feature_names():
    return load_model_assets().raw_feature_names


def test_every_model_feature_has_a_declared_type(feature_names):
    declared = set(CATEGORICAL_OPTIONS) | set(NUMERIC_RANGES) | set(BOOLEAN_FEATURES)
    assert set(feature_names) == declared


def test_option_labels_cover_all_categorical_values():
    for feature, options in CATEGORICAL_OPTIONS.items():
        assert feature in OPTION_LABELS, f"Thiếu nhãn tiếng Việt cho {feature}"
        assert set(OPTION_LABELS[feature]) == set(options), feature


def test_defaults_are_valid_for_every_feature(feature_names):
    assert set(DEFAULT_VALUES) == set(feature_names)

    for feature, value in DEFAULT_VALUES.items():
        if feature in CATEGORICAL_OPTIONS:
            assert value in CATEGORICAL_OPTIONS[feature]
        elif feature in NUMERIC_RANGES:
            low, high = NUMERIC_RANGES[feature]
            assert low <= value <= high


def test_sample_profiles_are_valid(feature_names):
    for name, profile in SAMPLE_PROFILES.items():
        validation = validate_input_dataframe(
            pd.DataFrame([profile], columns=feature_names), feature_names
        )
        assert validation["is_valid"], f"Hồ sơ '{name}' không hợp lệ: {validation['errors']}"


def test_api_schema_matches_sample_profile(feature_names):
    for profile in SAMPLE_PROFILES.values():
        model = ChurnProfileRequest(**profile)
        assert set(model.model_dump()) == set(feature_names)


def test_api_schema_rejects_out_of_range_numeric():
    profile = SAMPLE_PROFILES["Khách hàng trung bình"].copy()
    profile["MonthlyCharges"] = 9999

    with pytest.raises(Exception):
        ChurnProfileRequest(**profile)


def test_api_schema_rejects_unknown_field():
    profile = SAMPLE_PROFILES["Khách hàng trung bình"].copy()
    profile["unknown_column"] = 1

    with pytest.raises(Exception):
        ChurnProfileRequest(**profile)


def test_validator_flags_invalid_categorical_value(feature_names):
    profile = SAMPLE_PROFILES["Khách hàng trung bình"].copy()
    profile["Contract"] = "Lifetime"

    validation = validate_input_dataframe(
        pd.DataFrame([profile], columns=feature_names), feature_names
    )
    assert not validation["is_valid"]
    assert any("Contract" in error for error in validation["errors"])
