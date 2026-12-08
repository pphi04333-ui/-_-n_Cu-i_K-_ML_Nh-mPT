# Trang 2: nhập hồ sơ một khách hàng -> xác suất churn, yếu tố ảnh hưởng và gợi ý giữ chân

import streamlit as st

st.set_page_config(
    page_title="Dự đoán khách hàng | ChurnPredict",
    page_icon=":dart:",
    layout="wide",
)

from sklearn import set_config

from src.config import (
    CATEGORICAL_OPTIONS,
    DEFAULT_VALUES,
    FEATURE_HELP_TEXT,
    FORM_GROUPS,
    NUMERIC_RANGES,
    SAMPLE_PROFILES,
)
from src.helpers import format_currency, format_percent, get_friendly_label, get_option_label
from src.inference_client import get_inference_mode_label, predict_churn_profile_via_client
from src.loader import load_css, load_model_assets
from src.prediction_service import PredictionInputError
from src.predictor import build_input_dataframe, coerce_input_types
from src.ui_components import (
    render_factor_list,
    render_page_header,
    render_probability_card,
    render_section_title,
)


set_config(transform_output="pandas")

css = load_css()
if css:
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

try:
    assets = load_model_assets()
except Exception as exc:
    st.error(f"Không tải được mô hình: {exc}")
    st.stop()

raw_feature_names = assets.raw_feature_names


def render_input_widget(feature: str):
    label = get_friendly_label(feature)
    help_text = FEATURE_HELP_TEXT.get(feature)
    current_value = st.session_state.form_data.get(feature, DEFAULT_VALUES.get(feature))

    if feature in NUMERIC_RANGES:
        min_val, max_val = NUMERIC_RANGES[feature]
        is_float = isinstance(min_val, float) or isinstance(max_val, float)

        if feature == "SeniorCitizen":
            st.session_state.form_data[feature] = st.selectbox(
                label,
                options=[0, 1],
                index=0 if not current_value else 1,
                format_func=lambda value: "Có" if value == 1 else "Không",
                help=help_text,
            )
        elif feature == "tenure":
            st.session_state.form_data[feature] = st.slider(
                label,
                min_value=int(min_val),
                max_value=int(max_val),
                value=int(current_value),
                help=help_text,
            )
        else:
            step = 1.0 if is_float else 1
            st.session_state.form_data[feature] = st.number_input(
                label,
                min_value=float(min_val) if is_float else int(min_val),
                max_value=float(max_val) if is_float else int(max_val),
                value=float(current_value) if is_float else int(current_value),
                step=step,
                help=help_text,
            )

    elif feature in CATEGORICAL_OPTIONS:
        options = CATEGORICAL_OPTIONS[feature]
        value = current_value if current_value in options else options[0]
        st.session_state.form_data[feature] = st.selectbox(
            label,
            options=options,
            index=options.index(value),
            format_func=lambda option, feat=feature: get_option_label(feat, option),
            help=help_text,
        )


def render_result(result):
    render_probability_card(
        probability=result.churn_probability,
        risk_band=result.risk_band,
        color=result.risk_color,
        threshold=result.threshold,
    )

    st.markdown("")
    if result.will_churn:
        st.error(
            f"Khách hàng được dự đoán **sẽ rời bỏ** (xác suất {format_percent(result.churn_probability)} "
            f"≥ ngưỡng {format_percent(result.threshold, 0)})."
        )
    else:
        st.success(
            f"Khách hàng được dự đoán **tiếp tục sử dụng** (xác suất {format_percent(result.churn_probability)} "
            f"< ngưỡng {format_percent(result.threshold, 0)})."
        )

    st.markdown("#### Vì sao mô hình đưa ra kết quả này?")
    st.caption(
        "Đóng góp của từng đặc trưng, tính bằng mức thay đổi xác suất churn khi thay "
        "giá trị của khách hàng bằng giá trị tham chiếu của tập huấn luyện."
    )
    render_factor_list(result.top_risk_factors, max_items=6)

    st.markdown("#### Gợi ý hành động giữ chân")
    for recommendation in result.recommendations:
        st.markdown(f"- {recommendation}")


if "selected_profile" not in st.session_state:
    st.session_state.selected_profile = "Khách hàng trung bình"

if "form_data" not in st.session_state:
    st.session_state.form_data = SAMPLE_PROFILES["Khách hàng trung bình"].copy()

render_page_header(
    "Dự đoán một khách hàng",
    "Nhập hồ sơ sử dụng dịch vụ và nhận xác suất rời bỏ, mức rủi ro cùng gợi ý giữ chân.",
)
st.caption(f"Chế độ suy luận: {get_inference_mode_label()}")

profile_names = list(SAMPLE_PROFILES.keys())
selected_profile = st.selectbox(
    "Chọn nhanh hồ sơ mẫu",
    options=profile_names,
    index=profile_names.index(st.session_state.selected_profile),
)

if selected_profile != st.session_state.selected_profile:
    st.session_state.selected_profile = selected_profile
    st.session_state.form_data = SAMPLE_PROFILES[selected_profile].copy()

tab_groups = list(FORM_GROUPS.keys())

with st.form("churn_single_form"):
    form_col, result_col = st.columns([1.7, 1], gap="large")

    with form_col:
        st.markdown("### Hồ sơ khách hàng")
        st.caption("Điều chỉnh các nhóm thông tin bên dưới rồi bấm dự đoán.")
        tabs = st.tabs(tab_groups)

        for tab, group_name in zip(tabs, tab_groups):
            with tab:
                group_features = [
                    feature for feature in FORM_GROUPS[group_name] if feature in raw_feature_names
                ]
                field_cols = st.columns(2, gap="medium")
                for index, feature in enumerate(group_features):
                    with field_cols[index % 2]:
                        render_input_widget(feature)

    with result_col:
        st.markdown("### Kết quả dự đoán")
        submitted = st.form_submit_button(
            "Dự đoán khả năng rời bỏ",
            type="primary",
            width="stretch",
        )

        if submitted:
            try:
                input_df = build_input_dataframe(st.session_state.form_data, raw_feature_names)
                input_df = coerce_input_types(input_df)

                with st.spinner("Đang chạy mô hình..."):
                    result = predict_churn_profile_via_client(input_df.iloc[0].to_dict())

                if result.warnings:
                    for warning in result.warnings:
                        st.warning(warning)

                render_result(result)

            except PredictionInputError as exc:
                for warning in exc.warnings:
                    st.warning(warning)
                st.error("Dữ liệu đầu vào không hợp lệ:")
                for error in exc.errors:
                    st.write(f"- {error}")
            except Exception as exc:
                st.error(f"Không thể hoàn tất dự đoán: {exc}")
        else:
            st.info("Điền hồ sơ và bấm nút để xem xác suất rời bỏ của khách hàng.")

st.markdown("---")
render_section_title(
    "Tóm tắt hồ sơ đang chọn",
    "Kiểm tra nhanh các giá trị quan trọng trước khi gửi dự đoán.",
)
summary_col1, summary_col2, summary_col3 = st.columns(3, gap="large")
with summary_col1:
    st.metric("Thâm niên", f"{int(st.session_state.form_data['tenure'])} tháng")
    st.metric("Hợp đồng", get_option_label("Contract", st.session_state.form_data["Contract"]))
with summary_col2:
    st.metric("Phí hằng tháng", format_currency(float(st.session_state.form_data["MonthlyCharges"])))
    st.metric("Tổng phí đã trả", format_currency(float(st.session_state.form_data["TotalCharges"])))
with summary_col3:
    st.metric(
        "Dịch vụ Internet",
        get_option_label("InternetService", st.session_state.form_data["InternetService"]),
    )
    st.metric(
        "Thanh toán",
        get_option_label("PaymentMethod", st.session_state.form_data["PaymentMethod"]),
    )
