# Trang 5: giới thiệu dự án (bài toán, dữ liệu, quy trình, kết quả thực nghiệm)

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Về dự án | ChurnPredict",
    page_icon=":books:",
    layout="wide",
)

from src.helpers import format_percent
from src.loader import load_css, load_dataset, load_model_assets
from src.ui_components import (
    render_kpi_cards,
    render_page_header,
    render_section_title,
    render_text_cards,
    render_workflow_strip,
)

css = load_css()
if css:
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

assets = load_model_assets()
metadata = assets.metadata or {}
df = load_dataset()

render_page_header(
    "Về dự án ChurnPredict",
    "Bài toán, dữ liệu, quy trình huấn luyện và kết quả thực nghiệm của mô hình dự đoán churn.",
    badge_text="Tài liệu dự án",
)

render_workflow_strip(
    ["Làm sạch dữ liệu", "Chia train/test", "Tiền xử lý", "So sánh mô hình", "Chọn ngưỡng", "Triển khai"]
)

render_section_title("Bài toán", "Vì sao dự đoán churn quan trọng với doanh nghiệp viễn thông?")
st.write(
    "Trong ngành viễn thông, chi phí giữ chân một khách hàng thấp hơn nhiều so với chi phí "
    "tìm khách hàng mới. Nếu dự đoán được khách hàng sắp rời bỏ, doanh nghiệp có thể chủ động "
    "chăm sóc, ưu đãi giá hoặc cải thiện dịch vụ đúng đối tượng. Đầu vào của bài toán là hồ sơ "
    "sử dụng dịch vụ, đầu ra là **xác suất khách hàng rời bỏ** (0–1), từ đó phân thành các mức "
    "rủi ro Thấp / Trung bình / Cao."
)

render_section_title("Dữ liệu")
if df is not None:
    churn_rate = (df["Churn"] == "Yes").mean()
    render_kpi_cards(
        [
            ("Số khách hàng", f"{len(df):,}"),
            ("Số đặc trưng", str(len(assets.raw_feature_names))),
            ("Tỷ lệ churn", format_percent(churn_rate)),
            ("Nguồn dữ liệu", "IBM Telco"),
        ]
    )

st.markdown("")
render_text_cards(
    [
        (
            "Nguồn dữ liệu",
            "Telco Customer Churn (IBM Sample Data), 7.043 khách hàng với 21 cột gốc, "
            "sau khi làm sạch còn 7.021 dòng và 19 đặc trưng đầu vào.",
        ),
        (
            "Biến mục tiêu",
            "Cột Churn nhận giá trị Yes/No, được chuyển thành 1/0 khi huấn luyện. "
            "Tập dữ liệu mất cân bằng: khoảng 26,5% khách hàng rời bỏ.",
        ),
        (
            "Đặc trưng",
            "Thông tin nhân khẩu, thâm niên, hợp đồng, 7 dịch vụ cộng thêm, "
            "phương thức thanh toán và phí sử dụng.",
        ),
    ]
)

render_section_title(
    "Kết quả thực nghiệm",
    "So sánh 4 mô hình bằng cross-validation 5 fold trên tập train, đánh giá cuối cùng trên tập test.",
)

comparison = metadata.get("model_comparison") or []
if comparison:
    comparison_df = pd.DataFrame(comparison)
    rename_map = {
        "model": "Mô hình",
        "cv_roc_auc": "CV ROC-AUC",
        "roc_auc": "Test ROC-AUC",
        "pr_auc": "PR-AUC",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
    }
    display_df = comparison_df[list(rename_map)].rename(columns=rename_map)
    for column in ["CV ROC-AUC", "Test ROC-AUC", "PR-AUC", "Accuracy", "Precision", "Recall", "F1"]:
        display_df[column] = display_df[column].map(lambda value: f"{value:.4f}")
    st.dataframe(display_df, width="stretch", hide_index=True)

    metrics = metadata.get("metrics", {})
    cm = metrics.get("confusion_matrix", {})

    col1, col2 = st.columns([1, 1], gap="large")
    with col1:
        st.markdown(f"**Mô hình được chọn:** {assets.best_model_name}")
        st.write(
            "Tiêu chí chọn: ROC-AUC cross-validation cao nhất. Sau khi chọn mô hình, "
            "ngưỡng phân loại được tối ưu bằng dự đoán out-of-fold trên tập train "
            "(tối đa hoá F1) để tránh rò rỉ dữ liệu từ tập test."
        )
        st.write(f"- Ngưỡng quyết định: **{assets.threshold:.2f}**")
        st.write(f"- ROC-AUC: **{metrics.get('roc_auc', 0):.4f}**")
        st.write(f"- PR-AUC: **{metrics.get('pr_auc', 0):.4f}**")
        st.write(f"- F1: **{metrics.get('f1', 0):.4f}**")
        st.write(f"- Recall: **{metrics.get('recall', 0):.4f}**")
        st.write(f"- Precision: **{metrics.get('precision', 0):.4f}**")
        st.write(f"- Accuracy: **{metrics.get('accuracy', 0):.4f}**")

    with col2:
        st.markdown("**Ma trận nhầm lẫn trên tập test**")
        if cm:
            cm_df = pd.DataFrame(
                [[cm.get("true_negative", 0), cm.get("false_positive", 0)],
                 [cm.get("false_negative", 0), cm.get("true_positive", 0)]],
                index=["Thực tế: Ở lại", "Thực tế: Rời bỏ"],
                columns=["Dự đoán: Ở lại", "Dự đoán: Rời bỏ"],
            )
            st.dataframe(cm_df, width="stretch")
            st.caption(
                "Recall cao hơn Precision là lựa chọn có chủ đích: bỏ sót khách hàng sắp rời bỏ "
                "tốn kém hơn việc liên hệ nhầm một khách hàng vẫn trung thành."
            )
else:
    st.info("Chưa có bảng so sánh mô hình trong metadata.")

render_section_title("Quy trình xử lý", "Tóm tắt pipeline đang chạy trong dự án.")
st.markdown(
    """
1. **Làm sạch dữ liệu:** bỏ `customerID`, loại dòng trùng, chuyển `TotalCharges` sang số
   (giá trị rỗng của khách hàng mới thành NaN và được điền median trong pipeline).
2. **Chia dữ liệu:** 80% train / 20% test, stratify theo nhãn churn.
3. **Tiền xử lý:** biến số được điền median + chuẩn hoá; biến phân loại được điền mode +
   one-hot encoding. Toàn bộ nằm trong một `Pipeline` để tránh rò rỉ dữ liệu.
4. **Huấn luyện:** tinh chỉnh Logistic Regression, Random Forest, Hist Gradient Boosting
   bằng `GridSearchCV` với 5-fold stratified cross-validation, thước đo ROC-AUC.
5. **Chọn ngưỡng:** tối đa hoá F1 trên dự đoán out-of-fold của tập train.
6. **Giải thích:** permutation importance toàn cục và ablation theo từng khách hàng.
7. **Triển khai:** Streamlit cho giao diện, FastAPI cho API, đóng gói Docker.
"""
)

render_section_title("Giới hạn & hướng phát triển")
st.warning(
    "Mô hình được huấn luyện trên dữ liệu mẫu công khai của IBM, không phải dữ liệu thật của "
    "một doanh nghiệp cụ thể. Kết quả mang ý nghĩa học thuật và minh hoạ quy trình, không nên "
    "dùng trực tiếp để ra quyết định kinh doanh."
)
st.markdown(
    """
- Dữ liệu mất cân bằng (26,5% churn) nên accuracy không phải thước đo phù hợp; báo cáo nên
  tập trung vào ROC-AUC, PR-AUC, Recall và F1.
- Chưa có thông tin theo thời gian, vì vậy mô hình không dự báo được *khi nào* khách hàng rời bỏ.
- Hướng phát triển: bổ sung dữ liệu hành vi theo thời gian, thử mô hình gradient boosting
  nâng cao (XGBoost/LightGBM), hiệu chỉnh xác suất (calibration) và A/B test chiến dịch giữ chân.
"""
)

render_section_title("Thông tin kỹ thuật")
tech_col1, tech_col2 = st.columns(2, gap="large")
with tech_col1:
    st.markdown("**Công nghệ**")
    st.markdown(
        "- Python 3.14, scikit-learn 1.9.1, pandas, numpy\n"
        "- Streamlit cho giao diện\n"
        "- FastAPI + Uvicorn cho API\n"
        "- Plotly cho biểu đồ, joblib để lưu mô hình"
    )
with tech_col2:
    st.markdown("**API endpoints**")
    st.markdown(
        "- `GET /health` — kiểm tra trạng thái\n"
        "- `GET /metadata` — thông tin mô hình\n"
        "- `POST /predict` — dự đoán một khách hàng\n"
        "- `POST /batch-predict` — dự đoán danh sách JSON\n"
        "- `POST /batch-predict-csv` — dự đoán từ file CSV"
    )

st.caption(
    "Nếu dùng kết quả trong báo cáo, hãy trích dẫn nguồn dữ liệu: "
    "IBM Telco Customer Churn Sample Dataset."
)
