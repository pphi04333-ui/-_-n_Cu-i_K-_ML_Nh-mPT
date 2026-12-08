"""Schema request/response của API. Pydantic lo phần kiểu dữ liệu và khoảng giá trị, sai là trả 422 luôn.

Các trường ở đây phải khớp đúng 19 feature mà model đang dùng, thêm/bớt là test fail.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChurnProfileRequest(BaseModel):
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
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.0,
                "TotalCharges": 190.0,
            }
        },
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["No", "Yes"]
    Dependents: Literal["No", "Yes"]
    tenure: int = Field(ge=0, le=72)
    PhoneService: Literal["No", "Yes"]
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "No internet service", "Yes"]
    OnlineBackup: Literal["No", "No internet service", "Yes"]
    DeviceProtection: Literal["No", "No internet service", "Yes"]
    TechSupport: Literal["No", "No internet service", "Yes"]
    StreamingTV: Literal["No", "No internet service", "Yes"]
    StreamingMovies: Literal["No", "No internet service", "Yes"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["No", "Yes"]
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: float = Field(ge=0, le=200)
    TotalCharges: float = Field(ge=0, le=10000)


class RiskFactor(BaseModel):
    feature: str
    label: str
    contribution: float
    direction: str


class PredictionResponse(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_band: str
    risk_color: str
    threshold: float
    top_risk_factors: list[RiskFactor]
    recommendations: list[str]
    warnings: list[str] = Field(default_factory=list)


class BatchPredictionRequest(BaseModel):
    records: list[ChurnProfileRequest] = Field(min_length=1)


class BatchRecordPrediction(BaseModel):
    row_id: int
    churn_probability: float
    will_churn: bool
    risk_band: str
    risk_color: str


class BatchPredictionResponse(BaseModel):
    count: int
    churn_count: int
    churn_rate: float
    average_probability: float
    predictions: list[BatchRecordPrediction]
    warnings: list[str] = Field(default_factory=list)


class MetadataResponse(BaseModel):
    model_name: str
    target: str
    positive_class: str
    features: list[str]
    feature_labels: dict[str, str]
    metrics: dict
    threshold: float
    training_date: str | None = None
    dataset_rows: int | None = None
    dataset_churn_rate: float | None = None
