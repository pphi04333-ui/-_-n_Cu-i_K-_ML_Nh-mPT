# Trang 1: tổng quan dữ liệu, tỷ lệ churn và chỉ số của model

import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Tổng quan | ChurnPredict",
    page_icon=":bar_chart:",
    layout="wide",
)

from src.explainer import tenure_churn_rates
from src.helpers import format_percent, get_friendly_label
from src.loader import load_css, load_dataset, load_model_assets
from src.ui_components import (
    render_kpi_cards,
    render_page_header,
    render_section_title,
)

css = load_css()
if css:
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

df = load_dataset()
assets = load_model_assets()
metadata = assets.metadata or {}

if df is None:
    st.error("Không tìm thấy dữ liệu tại data/telco_churn.csv")
    st.stop()

metrics = metadata.get("metrics", {})
churn_rate = (df["Churn"] == "Yes").mean()

render_page_header(
    "Tổng quan dữ liệu & mô hình",
    "Bức tranh tổng thể về khách hàng, tỷ lệ rời bỏ và chất lượng mô hình đang triển khai.",
    badge_text="Bảng điều khiển ChurnPredict",
)

render_kpi_cards(
    [
        ("Tổng số khách hàng", f"{len(df):,}"),
        ("Tỷ lệ rời bỏ (churn)", format_percent(churn_rate)),
        ("ROC-AUC trên tập test", f"{metrics.get('roc_auc', 0):.3f}"),
        ("F1-score", f"{metrics.get('f1', 0):.3f}"),
    ]
)

st.markdown("")
render_section_title(
    "Churn theo nhóm khách hàng",
    "Ba yếu tố phân nhóm có sức giải thích mạnh nhất trong dữ liệu Telco.",
)

chart_col1, chart_col2 = st.columns(2, gap="large")

with chart_col1:
    contract_counts = (
        df.groupby("Contract")["Churn"]
        .apply(lambda s: (s == "Yes").mean())
        .reset_index(name="churn_rate")
    )
    fig = px.bar(
        contract_counts,
        x="Contract",
        y="churn_rate",
        color="churn_rate",
        color_continuous_scale="Reds",
        labels={"Contract": "Loại hợp đồng", "churn_rate": "Tỷ lệ churn"},
        title="Tỷ lệ churn theo loại hợp đồng",
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

with chart_col2:
    internet_counts = (
        df.groupby("InternetService")["Churn"]
        .apply(lambda s: (s == "Yes").mean())
        .reset_index(name="churn_rate")
    )
    fig = px.bar(
        internet_counts,
        x="InternetService",
        y="churn_rate",
        color="churn_rate",
        color_continuous_scale="Blues",
        labels={"InternetService": "Dịch vụ Internet", "churn_rate": "Tỷ lệ churn"},
        title="Tỷ lệ churn theo dịch vụ Internet",
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

tenure_df = tenure_churn_rates(df)
fig = px.line(
    tenure_df,
    x="tenure_group",
    y="churn_rate",
    markers=True,
    labels={"tenure_group": "Thâm niên", "churn_rate": "Tỷ lệ churn"},
    title="Tỷ lệ churn theo số tháng gắn bó",
)
fig.update_yaxes(tickformat=".0%")
fig.update_layout(height=360)
st.plotly_chart(fig, width="stretch")

st.caption(
    "Khách hàng mới (dưới 12 tháng) và hợp đồng theo tháng có tỷ lệ rời bỏ cao nhất — "
    "đây cũng là hai đặc trưng quan trọng nhất của mô hình."
)

render_section_title("Xem nhanh dữ liệu", "10 dòng đầu tiên của tập dữ liệu Telco Customer Churn.")
preview_columns = [
    "tenure",
    "Contract",
    "InternetService",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]
preview = df[preview_columns].head(10).rename(
    columns={col: get_friendly_label(col) for col in preview_columns}
)
st.dataframe(preview, width="stretch", hide_index=True)

with st.expander("Thông tin mô hình đang sử dụng"):
    st.write(f"- Thuật toán: **{assets.best_model_name}**")
    st.write(f"- Ngưỡng quyết định: **{assets.threshold:.2f}**")
    st.write(f"- Số đặc trưng đầu vào: **{len(assets.raw_feature_names)}**")
    st.write(f"- Số dòng huấn luyện: **{metadata.get('dataset', {}).get('rows', 'n/a')}**")
    st.write(
        "- Chỉ số: "
        + ", ".join(
            f"{key} = {value:.3f}"
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        )
    )
