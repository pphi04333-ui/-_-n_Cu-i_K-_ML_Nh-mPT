# Trang 3: upload file CSV -> chấm điểm cả danh sách -> tải kết quả về

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Dự đoán hàng loạt | ChurnPredict",
    page_icon=":clipboard:",
    layout="wide",
)

from sklearn import set_config

from src.config import DATA_PATH
from src.helpers import format_percent
from src.inference_client import get_inference_mode_label, predict_churn_dataframe_via_client
from src.loader import load_css, load_model_assets
from src.prediction_service import PredictionInputError
from src.ui_components import (
    render_empty_state,
    render_kpi_cards,
    render_page_header,
    render_section_title,
)


set_config(transform_output="pandas")

css = load_css()
if css:
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

assets = load_model_assets()
raw_feature_names = assets.raw_feature_names

render_page_header(
    "Dự đoán hàng loạt từ CSV",
    "Tải lên danh sách khách hàng, mô hình sẽ chấm điểm từng dòng và xuất file kết quả.",
)
st.caption(f"Chế độ suy luận: {get_inference_mode_label()}")

with st.expander("Cấu trúc file CSV cần có", expanded=False):
    st.write("File phải có đủ các cột sau (giữ nguyên tên tiếng Anh như dữ liệu gốc):")
    st.code(", ".join(raw_feature_names), language="text")
    st.caption(
        "Cột `Churn` và `customerID` nếu có sẽ bị bỏ qua. "
        "Các cột thiếu giá trị ở `InternetService`, `Contract`, `PaymentMethod` sẽ được điền mặc định."
    )

template_df = pd.DataFrame(
    [
        {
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
        },
        {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 60,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 55.0,
            "TotalCharges": 3300.0,
        },
    ]
)

st.download_button(
    "Tải file CSV mẫu",
    data=template_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="mau_khach_hang.csv",
    mime="text/csv",
)

uploaded_file = st.file_uploader("Chọn file CSV danh sách khách hàng", type=["csv"])

if uploaded_file is None:
    render_empty_state("Chưa có file nào được tải lên. Hãy dùng file mẫu ở trên để thử.")
    st.stop()

try:
    uploaded_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Không đọc được file CSV: {exc}")
    st.stop()

if uploaded_df.empty:
    st.error("File CSV không có dòng dữ liệu nào.")
    st.stop()

st.success(f"Đã đọc **{len(uploaded_df):,}** dòng với **{len(uploaded_df.columns)}** cột.")
st.dataframe(uploaded_df.head(10), width="stretch", hide_index=True)

if not st.button("Chấm điểm toàn bộ khách hàng", type="primary"):
    st.stop()

try:
    with st.spinner("Đang chấm điểm..."):
        result = predict_churn_dataframe_via_client(uploaded_df, filename=uploaded_file.name)
except PredictionInputError as exc:
    for warning in exc.warnings:
        st.warning(warning)
    st.error("File CSV chưa đúng cấu trúc dữ liệu:")
    for error in exc.errors:
        st.write(f"- {error}")
    st.stop()
except Exception as exc:
    st.error(f"Không thể chấm điểm file: {exc}")
    st.stop()

for warning in result.warnings:
    st.warning(warning)

render_kpi_cards(
    [
        ("Số khách hàng", f"{result.count:,}"),
        ("Dự đoán rời bỏ", f"{result.churn_count:,}"),
        ("Tỷ lệ rời bỏ dự đoán", format_percent(result.churn_rate)),
        ("Xác suất trung bình", format_percent(result.average_probability)),
    ]
)

st.markdown("")
render_section_title(
    "Kết quả chấm điểm",
    "Sắp xếp theo xác suất rời bỏ giảm dần để ưu tiên liên hệ khách hàng nguy cơ cao.",
)

result_df = pd.DataFrame(result.predictions)
output_df = pd.concat([uploaded_df.reset_index(drop=True), result_df], axis=1)
output_df = output_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)

display_df = output_df.head(200).rename(
    columns={
        "row_id": "Dòng",
        "churn_probability": "Xác suất churn",
        "will_churn": "Dự đoán rời bỏ",
        "risk_band": "Mức rủi ro",
        "risk_color": "Màu",
    }
)
st.dataframe(display_df.drop(columns=["Màu"], errors="ignore"), width="stretch", hide_index=True)

st.download_button(
    "Tải kết quả đầy đủ (CSV)",
    data=output_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="ket_qua_du_doan_churn.csv",
    mime="text/csv",
    type="primary",
)

st.caption(
    "Kết quả dùng ngưỡng quyết định đã chọn khi huấn luyện. "
    "Khách hàng có xác suất cao nên được bộ phận chăm sóc khách hàng liên hệ trước."
)

with st.expander("Dùng dữ liệu mẫu trong dự án để thử nhanh"):
    if st.button("Chạy thử trên 50 khách hàng đầu của dataset"):
        try:
            demo_df = pd.read_csv(DATA_PATH).drop(columns=["Churn"], errors="ignore").drop(
                columns=["customerID"], errors="ignore"
            ).head(50)
            demo_result = predict_churn_dataframe_via_client(demo_df, filename="demo.csv")
            st.write(
                f"Đã chấm {demo_result.count} khách hàng, "
                f"{demo_result.churn_count} khách hàng có nguy cơ rời bỏ "
                f"({format_percent(demo_result.churn_rate)})."
            )
        except Exception as exc:
            st.error(f"Không chạy được dữ liệu mẫu: {exc}")
