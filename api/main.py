"""FastAPI backend: bọc mấy hàm trong src/prediction_service.py thành các endpoint cho bên ngoài gọi."""

from contextlib import asynccontextmanager
from io import StringIO

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    MetadataResponse,
    PredictionResponse,
    ChurnProfileRequest,
)
from src.artifact_loader import load_model_assets
from src.prediction_service import (
    PredictionInputError,
    build_model_metadata,
    predict_churn_batch,
    predict_churn_profile,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assets = load_model_assets()
    yield
    app.state.assets = None


app = FastAPI(
    title="ChurnPredict API",
    description="API dự đoán xác suất khách hàng rời bỏ dịch vụ (Telco Customer Churn).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "ChurnPredict API",
        "status": "ok",
        "docs": "/docs",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metadata", response_model=MetadataResponse)
def get_metadata(request: Request) -> dict:
    return build_model_metadata(request.app.state.assets)


@app.post("/predict", response_model=PredictionResponse)
def predict(profile: ChurnProfileRequest, request: Request) -> PredictionResponse:
    assets = request.app.state.assets

    try:
        result = predict_churn_profile(profile.model_dump(), assets)
    except PredictionInputError as exc:
        raise HTTPException(
            status_code=422,
            detail={"errors": exc.errors, "warnings": exc.warnings},
        ) from exc

    return PredictionResponse(
        churn_probability=result.churn_probability,
        will_churn=result.will_churn,
        risk_band=result.risk_band,
        risk_color=result.risk_color,
        threshold=result.threshold,
        top_risk_factors=result.top_risk_factors,
        recommendations=result.recommendations,
        warnings=result.warnings,
    )


@app.post("/batch-predict", response_model=BatchPredictionResponse)
def batch_predict(payload: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
    assets = request.app.state.assets
    records = [record.model_dump() for record in payload.records]

    try:
        result = predict_churn_batch(records, assets)
    except PredictionInputError as exc:
        raise HTTPException(
            status_code=422,
            detail={"errors": exc.errors, "warnings": exc.warnings},
        ) from exc

    return BatchPredictionResponse(
        count=result.count,
        churn_count=result.churn_count,
        churn_rate=result.churn_rate,
        average_probability=result.average_probability,
        predictions=result.predictions,
        warnings=result.warnings,
    )


@app.post("/batch-predict-csv", response_model=BatchPredictionResponse)
async def batch_predict_csv(request: Request, file: UploadFile = File(...)) -> BatchPredictionResponse:
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail={"errors": ["File tải lên phải có phần mở rộng .csv."]},
        )

    contents = await file.read()
    if not contents or not contents.strip():
        raise HTTPException(
            status_code=400,
            detail={"errors": ["File CSV rỗng."]},
        )

    try:
        csv_text = contents.decode("utf-8-sig")
        uploaded_df = pd.read_csv(StringIO(csv_text))
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail={"errors": ["File CSV phải được mã hoá UTF-8 hoặc UTF-8 có BOM."]},
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise HTTPException(
            status_code=400,
            detail={"errors": ["File CSV rỗng hoặc không có cột."]},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail={"errors": [f"Không đọc được file CSV: {exc}"]},
        ) from exc

    if uploaded_df.empty:
        raise HTTPException(
            status_code=400,
            detail={"errors": ["File CSV phải có ít nhất một dòng dữ liệu."]},
        )

    assets = request.app.state.assets
    matching_columns = [col for col in uploaded_df.columns if col in assets.raw_feature_names]
    if not matching_columns:
        raise HTTPException(
            status_code=400,
            detail={
                "errors": [
                    "File CSV không chứa cột đầu vào nào mà mô hình mong đợi.",
                    f"Cần ít nhất một trong các cột: {assets.raw_feature_names}",
                ]
            },
        )

    records = uploaded_df.to_dict(orient="records")

    try:
        result = predict_churn_batch(records, assets)
    except PredictionInputError as exc:
        raise HTTPException(
            status_code=422,
            detail={"errors": exc.errors, "warnings": exc.warnings},
        ) from exc

    return BatchPredictionResponse(
        count=result.count,
        churn_count=result.churn_count,
        churn_rate=result.churn_rate,
        average_probability=result.average_probability,
        predictions=result.predictions,
        warnings=result.warnings,
    )
