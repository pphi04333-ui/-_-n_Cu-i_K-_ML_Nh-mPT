import httpx
import pandas as pd

from src import inference_client
from src.config import SAMPLE_PROFILES
from src.inference_client import BatchPredictionResult, SinglePredictionResult


def test_get_api_base_url_strips_trailing_slash(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8000/")

    assert inference_client.get_api_base_url() == "http://127.0.0.1:8000"


def test_predict_profile_uses_api_when_configured(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8000")

    def fake_post_json(api_base_url, path, payload):
        assert path == "/predict"
        assert payload["tenure"] == 2
        return {
            "churn_probability": 0.81,
            "will_churn": True,
            "risk_band": "Cao",
            "risk_color": "#e11d48",
            "threshold": 0.32,
            "top_risk_factors": [],
            "recommendations": ["Gọi chăm sóc khách hàng."],
            "warnings": [],
        }

    monkeypatch.setattr(inference_client, "_post_json", fake_post_json)

    result = inference_client.predict_churn_profile_via_client(
        SAMPLE_PROFILES["Khách hàng nguy cơ cao"]
    )

    assert result.inference_mode == "api"
    assert result.churn_probability == 0.81
    assert result.will_churn is True


def test_predict_profile_falls_back_when_api_unavailable(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8000")

    def fake_post_json(api_base_url, path, payload):
        raise httpx.ConnectError("connection refused")

    def fake_local(record, warnings=None):
        return SinglePredictionResult(
            churn_probability=0.4,
            will_churn=True,
            risk_band="Trung bình",
            risk_color="#d97706",
            threshold=0.32,
            top_risk_factors=[],
            recommendations=["Fallback."],
            warnings=warnings or [],
            inference_mode="local",
        )

    monkeypatch.setattr(inference_client, "_post_json", fake_post_json)
    monkeypatch.setattr(inference_client, "_predict_local", fake_local)

    result = inference_client.predict_churn_profile_via_client(
        SAMPLE_PROFILES["Khách hàng trung bình"]
    )

    assert result.inference_mode == "local"
    assert any("suy luận cục bộ" in warning for warning in result.warnings)


def test_predict_dataframe_uses_csv_endpoint(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8000")

    def fake_post_csv(api_base_url, path, csv_bytes, filename):
        assert path == "/batch-predict-csv"
        assert filename == "khach_hang.csv"
        assert b"tenure" in csv_bytes
        return {
            "count": 1,
            "churn_count": 1,
            "churn_rate": 1.0,
            "average_probability": 0.7,
            "predictions": [
                {
                    "row_id": 1,
                    "churn_probability": 0.7,
                    "will_churn": True,
                    "risk_band": "Cao",
                    "risk_color": "#e11d48",
                }
            ],
            "warnings": [],
        }

    monkeypatch.setattr(inference_client, "_post_csv", fake_post_csv)

    result = inference_client.predict_churn_dataframe_via_client(
        pd.DataFrame([SAMPLE_PROFILES["Khách hàng nguy cơ cao"]]),
        filename="khach_hang.csv",
    )

    assert isinstance(result, BatchPredictionResult)
    assert result.inference_mode == "api"
    assert result.count == 1
    assert result.churn_rate == 1.0
