# Trang 4: phân tích yếu tố nào ảnh hưởng mạnh tới việc khách hàng rời bỏ

import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Phân tích yếu tố | ChurnPredict",
    page_icon=":mag:",
    layout="wide",
)

from src.explainer import global_feature_importance, segment_churn_rates, tenure_churn_rates
from src.helpers import format_percent, get_friendly_label, get_option_label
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

if df is None:
    st.error("Không tìm thấy dữ liệu tại data/telco_churn.csv")
    st.stop()

render_page_header(
    "Yếu tố nào khiến khách hàng rời bỏ?",
    "Kết hợp tầm quan trọng toàn cục của mô hình với tỷ lệ churn thực tế theo từng nhóm khách hàng.",
    badge_text="Phân tích & giải thích mô hình",
)

importance = global_feature_importance(assets.metadata)
top_features = importance.head(10)

render_kpi_cards(
    [
        ("Thuật toán", assets.best_model_name),
        ("Ngưỡng quyết định", f"{assets.threshold * 100:.0f}%"),
        ("Đặc trưng quan trọng nhất", top_features.iloc[0]["label"] if len(top_features) else "n/a"),
        ("Số đặc trưng", str(len(assets.raw_feature_names))),
    ]
)

render_section_title(
    "Tầm quan trọng đặc trưng toàn cục",
    "Đo bằng permutation importance trên tập test: mức giảm ROC-AUC khi xáo trộn từng đặc trưng.",
)

if len(top_features):
    chart_df = top_features.sort_values("importance_mean")
    fig = px.bar(
        chart_df,
        x="importance_mean",
        y="label",
        orientation="h",
        color="importance_mean",
        color_continuous_scale="Viridis",
        labels={"importance_mean": "Mức giảm ROC-AUC", "label": "Đặc trưng"},
    )
    fig.update_layout(height=460, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Ba yếu tố dẫn đầu là thâm niên (tenure), loại hợp đồng (Contract) và dịch vụ Internet. "
        "Điều này khớp với thực tế: hợp đồng theo tháng và khách hàng mới dễ rời bỏ hơn."
    )
else:
    st.info("Chưa có dữ liệu tầm quan trọng trong metadata. Hãy huấn luyện lại mô hình.")

render_section_title(
    "Tỷ lệ churn thực tế theo nhóm",
    "Chọn một chiều phân tích để xem nhóm khách hàng nào rời bỏ nhiều nhất.",
)

segment_options = {
    "Loại hợp đồng": "Contract",
    "Dịch vụ Internet": "InternetService",
    "Phương thức thanh toán": "PaymentMethod",
    "Hỗ trợ kỹ thuật": "TechSupport",
    "Bảo mật trực tuyến": "OnlineSecurity",
    "Khách hàng cao tuổi": "SeniorCitizen",
}
selected_label = st.selectbox("Chiều phân tích", list(segment_options.keys()))
selected_column = segment_options[selected_label]

segment_df = segment_churn_rates(df, selected_column)
segment_df["label"] = segment_df[selected_column].astype(str).map(
    lambda value: get_option_label(selected_column, value)
)
segment_df = segment_df.sort_values("churn_rate", ascending=False)

chart_col, table_col = st.columns([1.4, 1], gap="large")

with chart_col:
    fig = px.bar(
        segment_df,
        x="label",
        y="churn_rate",
        text=segment_df["churn_rate"].map(lambda value: f"{value:.1%}"),
        color="churn_rate",
        color_continuous_scale="Reds",
        labels={"label": selected_label, "churn_rate": "Tỷ lệ churn"},
        title=f"Tỷ lệ churn theo {selected_label.lower()}",
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(coloraxis_showscale=False, height=420)
    st.plotly_chart(fig, width="stretch")

with table_col:
    display_table = segment_df[["label", "total", "churned", "churn_rate"]].rename(
        columns={
            "label": selected_label,
            "total": "Số khách",
            "churned": "Rời bỏ",
            "churn_rate": "Tỷ lệ",
        }
    )
    display_table["Tỷ lệ"] = display_table["Tỷ lệ"].map(lambda value: format_percent(value))
    st.dataframe(display_table, width="stretch", hide_index=True)

st.markdown("")
render_section_title("Tỷ lệ churn theo thâm niên")
tenure_df = tenure_churn_rates(df)
tenure_df["churn_rate_display"] = tenure_df["churn_rate"].map(
    lambda value: f"{value:.1%}" if value == value else "n/a"
)

fig = px.bar(
    tenure_df,
    x="tenure_group",
    y="churn_rate",
    text="churn_rate_display",
    color="churn_rate",
    color_continuous_scale="Oranges",
    labels={"tenure_group": "Nhóm thâm niên", "churn_rate": "Tỷ lệ churn"},
)
fig.update_yaxes(tickformat=".0%")
fig.update_layout(coloraxis_showscale=False, height=380)
st.plotly_chart(fig, width="stretch")

st.info(
    "Cách đọc kết quả: đặc trưng càng quan trọng thì mô hình càng dựa vào nó để dự đoán. "
    "Tỷ lệ churn theo nhóm cho biết xu hướng thực tế trong dữ liệu, không phải quan hệ nhân quả. "
    "Ví dụ: hợp đồng theo tháng có churn cao, nhưng không có nghĩa hợp đồng là nguyên nhân duy nhất."
)
