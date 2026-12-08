"""Mấy hàm format để hiển thị: nhãn tiếng Việt, phần trăm, tiền, emoji.

Để riêng một file cho các trang khỏi phải viết lại mấy dòng format giống nhau.
"""

from src.config import FRIENDLY_LABELS, OPTION_LABELS


def get_friendly_label(feature: str) -> str:
    return FRIENDLY_LABELS.get(feature, feature)


def get_option_label(feature: str, value: str) -> str:
    return OPTION_LABELS.get(feature, {}).get(value, value)


def format_percent(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def risk_emoji(risk_band: str) -> str:
    return {"Cao": "🔴", "Trung bình": "🟠"}.get(risk_band, "🟢")
