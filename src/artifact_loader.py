"""Nạp model và mấy file đi kèm (tên feature, giá trị tham chiếu, metadata) đúng một lần rồi cache lại."""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import joblib
from sklearn import set_config

from src.config import (
    METADATA_PATH,
    PIPELINE_PATH,
    RAW_FEATURES_PATH,
    REFERENCE_VALUES_PATH,
)


set_config(transform_output="pandas")


@dataclass(frozen=True)
class ModelAssets:
    pipeline: Any
    raw_feature_names: list[str]
    reference_values: dict[str, Any]
    metadata: dict[str, Any] | None
    threshold: float
    best_model_name: str


def _load_json_if_exists(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Load model khá nặng nên cache lại, gọi bao nhiêu lần cũng chỉ đọc file một lần
@lru_cache(maxsize=1)
def load_model_assets() -> ModelAssets:
    pipeline = joblib.load(PIPELINE_PATH)
    raw_feature_names = joblib.load(RAW_FEATURES_PATH)
    reference_values = joblib.load(REFERENCE_VALUES_PATH)
    metadata = _load_json_if_exists(METADATA_PATH) or {}

    if hasattr(pipeline, "set_output"):
        pipeline.set_output(transform="pandas")

    return ModelAssets(
        pipeline=pipeline,
        raw_feature_names=list(raw_feature_names),
        reference_values=dict(reference_values),
        metadata=metadata,
        threshold=float(metadata.get("decision_threshold", 0.5)),
        best_model_name=str(metadata.get("final_model_name", "Mô hình phân loại")),
    )
