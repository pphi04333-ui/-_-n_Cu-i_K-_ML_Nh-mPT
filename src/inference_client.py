"""Client gọi FastAPI. Không cấu hình API_BASE_URL hoặc API chết thì tự chuyển sang chạy model tại máy."""

import os
from dataclasses import dataclass
from typing import Any

import httpx
import pandas as pd

from src.artifact_loader import load_model_assets
from src.prediction_service import (
    PredictionInputError,
    predict_churn_batch,
    predict_churn_profile,
)


DEFAULT_TIMEOUT_SECONDS = 15.0
API_BASE_URL_ENV_VAR = "API_BASE_URL"


@dataclass(frozen=True)
class SinglePredictionResult:
    churn_probability: float
    will_churn: bool
    risk_band: str
    risk_color: str
    threshold: float
    top_risk_factors: list[dict[str, Any]]
    recommendations: list[str]
    warnings: list[str]
    inference_mode: str


@dataclass(frozen=True)
class BatchPredictionResult:
    count: int
    churn_count: int
    churn_rate: float
    average_probability: float
    predictions: list[dict[str, Any]]
    warnings: list[str]
    inference_mode: str


def get_api_base_url() -> str | None:
    value = os.getenv(API_BASE_URL_ENV_VAR)
    if value and value.strip():
        return value.strip().rstrip("/")
    return None


def get_inference_mode_label() -> str:
    if get_api_base_url():
        return "Đang gọi FastAPI backend"
    return "Suy luận cục bộ (không cần API)"


def _api_detail_to_error(detail: Any) -> PredictionInputError:
    if isinstance(detail, dict):
        errors = detail.get("errors")
        warnings = detail.get("warnings")
        if isinstance(errors, list):
            return PredictionInputError(
                errors=[str(error) for error in errors],
                warnings=[str(warning) for warning in warnings or []],
            )
    return PredictionInputError(errors=[str(detail)])


def _post_json(api_base_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = httpx.post(f"{api_base_url}{path}", json=payload, timeout=DEFAULT_TIMEOUT_SECONDS)
    if response.status_code in (400, 422):
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise _api_detail_to_error(detail)
    response.raise_for_status()
    return response.json()


def _post_csv(api_base_url: str, path: str, csv_bytes: bytes, filename: str) -> dict[str, Any]:
    response = httpx.post(
        f"{api_base_url}{path}",
        files={"file": (filename, csv_bytes, "text/csv")},
        timeout=DEFAULT_TIMEOUT_SECONDS,
    )
    if response.status_code in (400, 422):
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise _api_detail_to_error(detail)
    response.raise_for_status()
    return response.json()


def _predict_local(record: dict[str, Any], warnings: list[str] | None = None) -> SinglePredictionResult:
    assets = load_model_assets()
    result = predict_churn_profile(record, assets)

    return SinglePredictionResult(
        churn_probability=result.churn_probability,
        will_churn=result.will_churn,
        risk_band=result.risk_band,
        risk_color=result.risk_color,
        threshold=result.threshold,
        top_risk_factors=result.top_risk_factors,
        recommendations=result.recommendations,
        warnings=[*(warnings or []), *result.warnings],
        inference_mode="local",
    )


def _predict_batch_local(records: list[dict[str, Any]], warnings: list[str] | None = None) -> BatchPredictionResult:
    assets = load_model_assets()
    result = predict_churn_batch(records, assets)

    return BatchPredictionResult(
        count=result.count,
        churn_count=result.churn_count,
        churn_rate=result.churn_rate,
        average_probability=result.average_probability,
        predictions=result.predictions,
        warnings=[*(warnings or []), *result.warnings],
        inference_mode="local",
    )


def predict_churn_profile_via_client(record: dict[str, Any]) -> SinglePredictionResult:
    api_base_url = get_api_base_url()
    if not api_base_url:
        return _predict_local(record)

    try:
        payload = _post_json(api_base_url, "/predict", record)
    except PredictionInputError:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        return _predict_local(
            record,
            warnings=[f"Không kết nối được FastAPI, đã dùng suy luận cục bộ. Chi tiết: {exc}"],
        )

    return SinglePredictionResult(
        churn_probability=float(payload["churn_probability"]),
        will_churn=bool(payload["will_churn"]),
        risk_band=str(payload["risk_band"]),
        risk_color=str(payload.get("risk_color", "#e11d48")),
        threshold=float(payload.get("threshold", 0.5)),
        top_risk_factors=list(payload.get("top_risk_factors", [])),
        recommendations=[str(item) for item in payload.get("recommendations", [])],
        warnings=[str(item) for item in payload.get("warnings", [])],
        inference_mode="api",
    )


def predict_churn_dataframe_via_client(
    batch_df: pd.DataFrame, filename: str = "khach_hang.csv"
) -> BatchPredictionResult:
    records = batch_df.to_dict(orient="records")
    api_base_url = get_api_base_url()
    if not api_base_url:
        return _predict_batch_local(records)

    try:
        csv_bytes = batch_df.to_csv(index=False).encode("utf-8-sig")
        payload = _post_csv(api_base_url, "/batch-predict-csv", csv_bytes, filename)
    except PredictionInputError:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        return _predict_batch_local(
            records,
            warnings=[f"Không kết nối được FastAPI, đã dùng suy luận cục bộ. Chi tiết: {exc}"],
        )

    return BatchPredictionResult(
        count=int(payload["count"]),
        churn_count=int(payload["churn_count"]),
        churn_rate=float(payload["churn_rate"]),
        average_probability=float(payload["average_probability"]),
        predictions=list(payload.get("predictions", [])),
        warnings=[str(item) for item in payload.get("warnings", [])],
        inference_mode="api",
    )
