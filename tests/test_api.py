import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import SAMPLE_PROFILES


@pytest.fixture(scope="module")
def client():
    # Phải dùng context manager thì lifespan mới chạy, có vậy model mới được nạp vào app.state
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")
    payload = response.json()

    assert response.status_code == 200
    assert payload["service"] == "ChurnPredict API"
    assert payload["status"] == "ok"
    assert payload["docs"] == "/docs"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metadata_endpoint_contains_model_contract(client):
    response = client.get("/metadata")
    payload = response.json()

    assert response.status_code == 200
    assert payload["target"] == "Churn"
    assert len(payload["features"]) == 19
    assert payload["metrics"]["roc_auc"] > 0.5
    assert payload["threshold"] > 0
    assert payload["feature_labels"]["tenure"] == "Số tháng gắn bó"


def test_predict_endpoint_returns_probability_and_explanation(client):
    response = client.post("/predict", json=SAMPLE_PROFILES["Khách hàng nguy cơ cao"])
    payload = response.json()

    assert response.status_code == 200
    assert 0 <= payload["churn_probability"] <= 1
    assert isinstance(payload["will_churn"], bool)
    assert payload["risk_band"] in {"Cao", "Trung bình", "Thấp"}
    assert payload["recommendations"]
    assert payload["top_risk_factors"]


def test_predict_endpoint_orders_risk_profiles_correctly(client):
    loyal = client.post("/predict", json=SAMPLE_PROFILES["Khách hàng trung thành"]).json()
    risky = client.post("/predict", json=SAMPLE_PROFILES["Khách hàng nguy cơ cao"]).json()

    assert risky["churn_probability"] > loyal["churn_probability"]


def test_predict_endpoint_rejects_invalid_input(client):
    invalid_profile = SAMPLE_PROFILES["Khách hàng trung bình"].copy()
    invalid_profile["tenure"] = 500

    response = client.post("/predict", json=invalid_profile)

    assert response.status_code == 422


def test_batch_predict_endpoint_returns_all_records(client):
    records = list(SAMPLE_PROFILES.values())

    response = client.post("/batch-predict", json={"records": records})
    payload = response.json()

    assert response.status_code == 200
    assert payload["count"] == 3
    assert len(payload["predictions"]) == 3
    assert 0 <= payload["average_probability"] <= 1
    assert 0 <= payload["churn_rate"] <= 1


def test_batch_predict_csv_endpoint_returns_all_records(client):
    csv_bytes = pd.DataFrame(list(SAMPLE_PROFILES.values())).to_csv(index=False).encode("utf-8")

    response = client.post(
        "/batch-predict-csv",
        files={"file": ("khach_hang.csv", csv_bytes, "text/csv")},
    )
    payload = response.json()

    assert response.status_code == 200
    assert payload["count"] == 3
    assert 0 <= payload["churn_rate"] <= 1


def test_batch_predict_csv_fills_allowed_missing_categorical_values(client):
    records = [profile.copy() for profile in SAMPLE_PROFILES.values()]
    records[0]["Contract"] = ""
    records[1]["PaymentMethod"] = None
    csv_bytes = pd.DataFrame(records).to_csv(index=False).encode("utf-8")

    response = client.post(
        "/batch-predict-csv",
        files={"file": ("khach_hang.csv", csv_bytes, "text/csv")},
    )
    payload = response.json()

    assert response.status_code == 200
    assert any("Contract" in warning for warning in payload["warnings"])
    assert any("PaymentMethod" in warning for warning in payload["warnings"])


def test_batch_predict_csv_rejects_non_csv_file(client):
    response = client.post(
        "/batch-predict-csv",
        files={"file": ("khach_hang.txt", b"not,a,csv", "text/plain")},
    )

    assert response.status_code == 400
    assert ".csv" in response.json()["detail"]["errors"][0]


def test_batch_predict_csv_rejects_empty_file(client):
    response = client.post(
        "/batch-predict-csv",
        files={"file": ("khach_hang.csv", b"", "text/csv")},
    )

    assert response.status_code == 400


def test_batch_predict_csv_rejects_unmatched_schema(client):
    csv_bytes = pd.DataFrame([{"Wrong_Column": "value"}]).to_csv(index=False).encode("utf-8")

    response = client.post(
        "/batch-predict-csv",
        files={"file": ("khach_hang.csv", csv_bytes, "text/csv")},
    )

    assert response.status_code == 400
    assert "cột đầu vào" in response.json()["detail"]["errors"][0]


def test_batch_predict_csv_rejects_invalid_categorical_value(client):
    records = [SAMPLE_PROFILES["Khách hàng trung bình"].copy()]
    records[0]["Contract"] = "Lifetime"
    csv_bytes = pd.DataFrame(records).to_csv(index=False).encode("utf-8")

    response = client.post(
        "/batch-predict-csv",
        files={"file": ("khach_hang.csv", csv_bytes, "text/csv")},
    )

    assert response.status_code == 422
