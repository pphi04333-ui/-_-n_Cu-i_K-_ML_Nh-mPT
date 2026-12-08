"""Giải thích model: yếu tố nào quan trọng trên toàn bộ dữ liệu và yếu tố nào đẩy rủi ro của từng khách."""

from typing import Any

import pandas as pd

from src.config import FRIENDLY_LABELS


def humanize_feature_name(name: str) -> str:
    return FRIENDLY_LABELS.get(name, name)


def global_feature_importance(metadata: dict[str, Any] | None) -> pd.DataFrame:
    """
    Bảng importance đã tính sẵn lúc train (permutation importance), ở đây chỉ đọc từ metadata ra.
    """
    rows = (metadata or {}).get("feature_importance") or []
    if not rows:
        return pd.DataFrame(columns=["feature", "label", "importance_mean", "importance_std"])

    df = pd.DataFrame(rows)
    df["label"] = df["feature"].map(humanize_feature_name)
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def explain_single_prediction(
    pipeline,
    input_df: pd.DataFrame,
    reference_values: dict[str, Any],
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """
    Giải thích cho một khách hàng cụ thể bằng cách thử thay từng đặc trưng (ablation).

    Cách làm: lần lượt thay giá trị của khách bằng giá trị tham chiếu (median/mode của
    tập huấn luyện) rồi xem xác suất churn giảm bao nhiêu:

        đóng góp = P(churn | hồ sơ hiện tại) - P(churn | đã thay đặc trưng bằng giá trị tham chiếu)

    Đóng góp dương là đặc trưng đó đang đẩy rủi ro lên, âm là đang kéo rủi ro xuống.
    """
    base_probability = float(pipeline.predict_proba(input_df)[0, 1])
    contributions: list[dict[str, Any]] = []

    for feature in input_df.columns:
        if feature not in reference_values:
            continue

        perturbed = input_df.copy()
        perturbed.loc[:, feature] = reference_values[feature]
        try:
            perturbed_probability = float(pipeline.predict_proba(perturbed)[0, 1])
        except Exception:
            continue

        delta = base_probability - perturbed_probability
        contributions.append(
            {
                "feature": feature,
                "label": humanize_feature_name(feature),
                "contribution": round(delta, 4),
                "direction": "Tăng rủi ro" if delta > 0 else "Giảm rủi ro",
            }
        )

    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return contributions[:top_n]


def segment_churn_rates(df: pd.DataFrame, column: str, target: str = "Churn") -> pd.DataFrame:
    """Tính tỷ lệ churn cho từng nhóm của một cột phân loại (Contract, InternetService...)."""
    grouped = (
        df.groupby(column)[target]
        .agg(total="count", churned=lambda s: (s == "Yes").sum())
        .reset_index()
    )
    grouped["churn_rate"] = grouped["churned"] / grouped["total"]
    return grouped.sort_values("churn_rate", ascending=False).reset_index(drop=True)


def tenure_churn_rates(df: pd.DataFrame, target: str = "Churn") -> pd.DataFrame:
    """Tỷ lệ churn theo nhóm thâm niên, chia mốc 6/12/24/48/72 tháng."""
    bins = [0, 6, 12, 24, 48, 72]
    labels = ["0-6 tháng", "7-12 tháng", "13-24 tháng", "25-48 tháng", "49-72 tháng"]
    binned = pd.cut(df["tenure"], bins=bins, labels=labels, include_lowest=True)

    grouped = (
        df.assign(tenure_group=binned)
        .groupby("tenure_group", observed=False)[target]
        .agg(total="count", churned=lambda s: (s == "Yes").sum())
        .reset_index()
    )
    grouped["churn_rate"] = grouped["churned"] / grouped["total"].replace(0, pd.NA)
    return grouped
