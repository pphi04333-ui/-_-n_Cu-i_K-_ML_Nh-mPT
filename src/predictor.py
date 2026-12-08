"""Mấy hàm dự đoán churn, viết một lần rồi dùng cho cả Streamlit và FastAPI."""

from typing import Any

import numpy as np
import pandas as pd

from src.config import BOOLEAN_FEATURES, NUMERIC_RANGES, RISK_BANDS


def build_input_dataframe(record: dict[str, Any], feature_names: list[str]) -> pd.DataFrame:
    """Tạo DataFrame 1 dòng, xếp cột đúng thứ tự feature_names mà model đã học."""
    row = {feature: record.get(feature) for feature in feature_names}
    return pd.DataFrame([row], columns=feature_names)


def coerce_input_types(df: pd.DataFrame) -> pd.DataFrame:
    """Ép mấy cột số về đúng kiểu số, vì dữ liệu từ form hay từ CSV có thể đang là chuỗi."""
    df = df.copy()
    for column in NUMERIC_RANGES:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in BOOLEAN_FEATURES:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)

    return df


def predict_single(pipeline, input_df: pd.DataFrame) -> float:
    """Trả về xác suất khách hàng rời bỏ (cột thứ 2 của predict_proba)."""
    probabilities = pipeline.predict_proba(input_df)
    return float(probabilities[0, 1])


def predict_batch(pipeline, batch_df: pd.DataFrame) -> np.ndarray:
    """Trả về mảng xác suất churn cho cả danh sách khách hàng."""
    return np.asarray(pipeline.predict_proba(batch_df)[:, 1], dtype=float)


def risk_band(probability: float) -> tuple[str, str, str]:
    """Dựa vào xác suất để xếp mức rủi ro, trả về (nhãn, màu, mô tả)."""
    for lower_bound, label, color, description in RISK_BANDS:
        if probability >= lower_bound:
            return label, color, description
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2], RISK_BANDS[-1][3]


def will_churn(probability: float, threshold: float) -> bool:
    return probability >= threshold


def generate_recommendations(record: dict[str, Any], probability: float, threshold: float) -> list[str]:
    """Sinh gợi ý giữ chân dựa trên vài đặc điểm nổi bật của khách hàng.

    Mỗi if là một "nếu khách như này thì nên làm gì", không có gì cao siêu.
    """
    recommendations: list[str] = []

    contract = str(record.get("Contract", ""))
    tenure = record.get("tenure")
    monthly_charges = record.get("MonthlyCharges")
    internet = str(record.get("InternetService", ""))

    if contract == "Month-to-month":
        recommendations.append(
            "Ưu đãi nâng cấp lên hợp đồng 1 năm hoặc 2 năm để giảm rủi ro rời bỏ."
        )

    if tenure is not None and float(tenure) <= 12:
        recommendations.append(
            "Tăng cường chăm sóc trong 12 tháng đầu: gọi kiểm tra trải nghiệm và hướng dẫn sử dụng dịch vụ."
        )

    if internet == "Fiber optic" and monthly_charges is not None and float(monthly_charges) >= 80:
        recommendations.append(
            "Rà soát mức phí cáp quang và đề xuất gói phù hợp hơn với nhu cầu thực tế."
        )

    if str(record.get("TechSupport", "")) == "No":
        recommendations.append(
            "Mời dùng thử gói hỗ trợ kỹ thuật miễn phí 1 tháng để tăng mức độ gắn kết."
        )

    if str(record.get("OnlineSecurity", "")) == "No":
        recommendations.append(
            "Giới thiệu gói bảo mật trực tuyến như một tiện ích gia tăng giá trị sử dụng."
        )

    if str(record.get("PaymentMethod", "")) == "Electronic check":
        recommendations.append(
            "Khuyến khích chuyển sang thanh toán tự động để giảm ma sát và rủi ro huỷ dịch vụ."
        )

    if str(record.get("Partner", "")) == "No" and str(record.get("Dependents", "")) == "No":
        recommendations.append(
            "Cá nhân hoá ưu đãi theo nhu cầu cá nhân vì khách hàng không có ràng buộc hộ gia đình."
        )

    if probability >= threshold:
        recommendations.insert(
            0,
            "Khách hàng đang ở nhóm nguy cơ: chuyển ngay cho bộ phận chăm sóc khách hàng để liên hệ trong 48 giờ.",
        )

    if not recommendations:
        recommendations.append(
            "Duy trì chăm sóc định kỳ và theo dõi biến động mức sử dụng hằng tháng."
        )

    return recommendations
