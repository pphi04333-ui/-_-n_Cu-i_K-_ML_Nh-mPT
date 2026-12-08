"""Phần service: nhận dữ liệu thô -> validate -> dự đoán -> giải thích -> gợi ý.

Cả Streamlit và FastAPI đều đi qua file này nên kết quả ở hai nơi luôn giống nhau.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.artifact_loader import ModelAssets
from src.config import (
    CATEGORICAL_DEFAULTS,
    CATEGORICAL_OPTIONS,
    FRIENDLY_LABELS,
    NUMERIC_RANGES,
)
from src.explainer import explain_single_prediction
from src.predictor import (
    build_input_dataframe,
    coerce_input_types,
    generate_recommendations,
    predict_batch,
    predict_single,
    risk_band,
    will_churn,
)
from src.validators import validate_input_dataframe


@dataclass(frozen=True)
class ChurnPredictionResult:
    churn_probability: float
    will_churn: bool
    risk_band: str
    risk_color: str
    threshold: float
    top_risk_factors: list[dict[str, Any]]
    recommendations: list[str]
    warnings: list[str]


@dataclass(frozen=True)
class BatchChurnResult:
    count: int
    churn_count: int
    churn_rate: float
    average_probability: float
    predictions: list[dict[str, Any]]
    warnings: list[str]


class PredictionInputError(ValueError):
    def __init__(self, errors: list[str], warnings: list[str] | None = None):
        super().__init__("Dữ liệu đầu vào không hợp lệ.")
        self.errors = errors
        self.warnings = warnings or []


def _missing_mask(series: pd.Series) -> pd.Series:
    text_values = series.astype("string").str.strip()
    return series.isna() | text_values.isna() | text_values.eq("")


def _validate_or_raise(df: pd.DataFrame, raw_feature_names: list[str]) -> list[str]:
    """Validate dữ liệu, sai thì raise luôn, ổn thì trả về danh sách warning."""
    validation = validate_input_dataframe(df, raw_feature_names)
    if not validation["is_valid"]:
        raise PredictionInputError(
            errors=validation["errors"],
            warnings=validation["warnings"],
        )
    return validation["warnings"]


def _prepare_batch_dataframe(
    records: list[dict[str, Any]], raw_feature_names: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Chuẩn bị dữ liệu batch trước khi chấm điểm: check cột, điền giá trị thiếu, ép kiểu..."""
    batch_df = pd.DataFrame(records)
    errors: list[str] = []
    warnings: list[str] = []

    missing_columns = [col for col in raw_feature_names if col not in batch_df.columns]
    extra_columns = [col for col in batch_df.columns if col not in raw_feature_names]

    if missing_columns:
        errors.append(f"Thiếu các cột bắt buộc: {missing_columns}")
    if extra_columns:
        warnings.append(f"Các cột thừa sẽ bị bỏ qua: {extra_columns}")
    if errors:
        raise PredictionInputError(errors=errors, warnings=warnings)

    batch_df = batch_df.copy()

    for column, (min_value, max_value) in NUMERIC_RANGES.items():
        if column not in batch_df.columns:
            continue

        missing = _missing_mask(batch_df[column])
        numeric_values = pd.to_numeric(batch_df[column], errors="coerce")
        invalid_numeric = numeric_values.isna() & ~missing

        if invalid_numeric.any():
            errors.append(f"Cột '{column}' có giá trị không phải số.")
            continue

        valid_values = numeric_values[~missing]
        out_of_range = (valid_values < min_value) | (valid_values > max_value)
        if out_of_range.any():
            errors.append(f"Cột '{column}' phải nằm trong khoảng {min_value} đến {max_value}.")

        missing_count = int(missing.sum())
        if missing_count:
            warnings.append(
                f"Cột '{column}' có {missing_count} giá trị thiếu; mô hình sẽ dùng median để điền."
            )

        batch_df.loc[:, column] = numeric_values

    for column, default_value in CATEGORICAL_DEFAULTS.items():
        if column not in batch_df.columns:
            continue

        missing = _missing_mask(batch_df[column])
        missing_count = int(missing.sum())
        if not missing_count:
            continue

        batch_df.loc[missing, column] = default_value
        warnings.append(
            f"Cột '{column}' có {missing_count} giá trị thiếu, đã điền '{default_value}'."
        )

    for column, valid_options in CATEGORICAL_OPTIONS.items():
        if column not in batch_df.columns:
            continue

        missing = _missing_mask(batch_df[column])
        if missing.any():
            errors.append(f"Cột '{column}' có giá trị bị thiếu.")
            continue

        actual_values = set(batch_df[column].dropna().astype(str).str.strip().unique())
        invalid_values = sorted(actual_values - set(valid_options))
        if invalid_values:
            errors.append(
                f"Cột '{column}' có giá trị không hợp lệ: {invalid_values}. "
                f"Giá trị cho phép: {valid_options}"
            )

        batch_df.loc[:, column] = batch_df[column].astype(str).str.strip()

    if errors:
        raise PredictionInputError(errors=errors, warnings=warnings)

    return batch_df[raw_feature_names], warnings


def predict_churn_profile(record: dict[str, Any], assets: ModelAssets) -> ChurnPredictionResult:
    input_df = build_input_dataframe(record, assets.raw_feature_names)
    input_df = coerce_input_types(input_df)
    warnings = _validate_or_raise(input_df, assets.raw_feature_names)

    probability = float(np.round(predict_single(assets.pipeline, input_df), 4))
    label, color, _ = risk_band(probability)
    churn_flag = will_churn(probability, assets.threshold)

    top_risk_factors = explain_single_prediction(
        pipeline=assets.pipeline,
        input_df=input_df,
        reference_values=assets.reference_values,
        top_n=8,
    )

    return ChurnPredictionResult(
        churn_probability=probability,
        will_churn=churn_flag,
        risk_band=label,
        risk_color=color,
        threshold=assets.threshold,
        top_risk_factors=top_risk_factors,
        recommendations=generate_recommendations(input_df.iloc[0].to_dict(), probability, assets.threshold),
        warnings=warnings,
    )


def predict_churn_batch(records: list[dict[str, Any]], assets: ModelAssets) -> BatchChurnResult:
    if not records:
        raise PredictionInputError(errors=["Cần ít nhất một khách hàng để dự đoán hàng loạt."])

    batch_df, warnings = _prepare_batch_dataframe(records, assets.raw_feature_names)
    probabilities = predict_batch(assets.pipeline, batch_df)

    predictions: list[dict[str, Any]] = []
    for index, probability in enumerate(probabilities):
        probability = float(np.round(probability, 4))
        label, color, _ = risk_band(probability)
        predictions.append(
            {
                "row_id": int(index + 1),
                "churn_probability": probability,
                "will_churn": bool(probability >= assets.threshold),
                "risk_band": label,
                "risk_color": color,
            }
        )

    churn_count = sum(1 for item in predictions if item["will_churn"])

    return BatchChurnResult(
        count=len(predictions),
        churn_count=churn_count,
        churn_rate=round(churn_count / len(predictions), 4),
        average_probability=round(float(np.mean(probabilities)), 4),
        predictions=predictions,
        warnings=warnings,
    )


def build_model_metadata(assets: ModelAssets) -> dict[str, Any]:
    metadata = assets.metadata or {}
    metrics = metadata.get("metrics") if isinstance(metadata.get("metrics"), dict) else {}

    return {
        "model_name": assets.best_model_name,
        "target": "Churn",
        "positive_class": "Yes (rời bỏ dịch vụ)",
        "features": assets.raw_feature_names,
        "feature_labels": {name: FRIENDLY_LABELS.get(name, name) for name in assets.raw_feature_names},
        "metrics": metrics,
        "threshold": assets.threshold,
        "training_date": metadata.get("training_date"),
        "dataset_rows": (metadata.get("dataset") or {}).get("rows"),
        "dataset_churn_rate": (metadata.get("dataset") or {}).get("churn_rate"),
    }
