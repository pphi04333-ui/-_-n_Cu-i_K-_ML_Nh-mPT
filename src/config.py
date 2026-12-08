# src/config.py
"""Cấu hình chung cho cả app: đường dẫn file, nhãn tiếng Việt, danh sách giá trị hợp lệ.

Mấy thứ nào dùng ở nhiều trang thì gom hết vào đây, sau này sửa một chỗ là cả app đổi theo.
"""

import os

# --- 1. Đường dẫn các file/thư mục trong project ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CSS_DIR = os.path.join(ASSETS_DIR, "css")

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

DATA_PATH = os.path.join(DATA_DIR, "telco_churn.csv")
SAMPLE_BATCH_PATH = os.path.join(DATA_DIR, "sample_batch.csv")

PIPELINE_PATH = os.path.join(MODELS_DIR, "churn_full_pipeline.joblib")
RAW_FEATURES_PATH = os.path.join(MODELS_DIR, "raw_feature_names.joblib")
REFERENCE_VALUES_PATH = os.path.join(MODELS_DIR, "reference_values.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

CSS_PATH = os.path.join(CSS_DIR, "styles.css")

TARGET_COLUMN = "Churn"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"

# Ngưỡng để quyết định khách có rời bỏ hay không: xác suất >= ngưỡng thì tính là churn
DECISION_THRESHOLD = 0.50


# --- 2. Nhãn tiếng Việt để hiển thị lên form ---
FRIENDLY_LABELS = {
    "gender": "Giới tính",
    "SeniorCitizen": "Khách hàng cao tuổi",
    "Partner": "Có người yêu / vợ chồng",
    "Dependents": "Có người phụ thuộc",
    "tenure": "Số tháng gắn bó",
    "PhoneService": "Dịch vụ điện thoại",
    "MultipleLines": "Nhiều đường dây",
    "InternetService": "Loại dịch vụ Internet",
    "OnlineSecurity": "Bảo mật trực tuyến",
    "OnlineBackup": "Sao lưu trực tuyến",
    "DeviceProtection": "Bảo vệ thiết bị",
    "TechSupport": "Hỗ trợ kỹ thuật",
    "StreamingTV": "Truyền hình trực tuyến",
    "StreamingMovies": "Phim trực tuyến",
    "Contract": "Loại hợp đồng",
    "PaperlessBilling": "Hoá đơn điện tử",
    "PaymentMethod": "Phương thức thanh toán",
    "MonthlyCharges": "Phí hằng tháng (USD)",
    "TotalCharges": "Tổng phí đã trả (USD)",
    "Churn": "Rời bỏ dịch vụ",
}

FEATURE_HELP_TEXT = {
    "gender": "Giới tính của khách hàng theo dữ liệu gốc.",
    "SeniorCitizen": "Khách hàng từ 65 tuổi trở lên hay không.",
    "Partner": "Khách hàng có đang sống cùng vợ/chồng hoặc người yêu hay không.",
    "Dependents": "Khách hàng có người phụ thuộc (con nhỏ, người thân) trong hộ gia đình hay không.",
    "tenure": "Số tháng khách hàng đã sử dụng dịch vụ của công ty.",
    "PhoneService": "Khách hàng có đăng ký dịch vụ điện thoại hay không.",
    "MultipleLines": "Khách hàng có nhiều hơn một đường dây điện thoại hay không.",
    "InternetService": "Công nghệ Internet khách hàng đang dùng: cáp quang, DSL hoặc không dùng.",
    "OnlineSecurity": "Khách hàng có đăng ký gói bảo mật trực tuyến hay không.",
    "OnlineBackup": "Khách hàng có đăng ký gói sao lưu dữ liệu trực tuyến hay không.",
    "DeviceProtection": "Khách hàng có đăng ký gói bảo vệ thiết bị hay không.",
    "TechSupport": "Khách hàng có đăng ký gói hỗ trợ kỹ thuật hay không.",
    "StreamingTV": "Khách hàng có dùng dịch vụ truyền hình trực tuyến hay không.",
    "StreamingMovies": "Khách hàng có dùng dịch vụ phim trực tuyến hay không.",
    "Contract": "Hợp đồng theo tháng, một năm hay hai năm. Đây là yếu tố ảnh hưởng mạnh nhất tới churn.",
    "PaperlessBilling": "Khách hàng có nhận hoá đơn điện tử thay vì hoá đơn giấy hay không.",
    "PaymentMethod": "Hình thức thanh toán: chuyển khoản, thẻ tín dụng hay séc điện tử.",
    "MonthlyCharges": "Số tiền khách hàng trả mỗi tháng (USD).",
    "TotalCharges": "Tổng số tiền khách hàng đã thanh toán cho tới thời điểm hiện tại (USD).",
}


# --- 3. Giá trị hợp lệ của biến phân loại (phải giống hệt giá trị trong dữ liệu gốc) ---
CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

# Nhãn tiếng Việt cho từng lựa chọn, để selectbox hiện "Có/Không" thay vì Yes/No
OPTION_LABELS = {
    "gender": {"Female": "Nữ", "Male": "Nam"},
    "Partner": {"No": "Không", "Yes": "Có"},
    "Dependents": {"No": "Không", "Yes": "Có"},
    "PhoneService": {"No": "Không", "Yes": "Có"},
    "MultipleLines": {"No": "Không", "No phone service": "Không dùng điện thoại", "Yes": "Có"},
    "InternetService": {"DSL": "DSL", "Fiber optic": "Cáp quang", "No": "Không dùng"},
    "OnlineSecurity": {"No": "Không", "No internet service": "Không dùng Internet", "Yes": "Có"},
    "OnlineBackup": {"No": "Không", "No internet service": "Không dùng Internet", "Yes": "Có"},
    "DeviceProtection": {"No": "Không", "No internet service": "Không dùng Internet", "Yes": "Có"},
    "TechSupport": {"No": "Không", "No internet service": "Không dùng Internet", "Yes": "Có"},
    "StreamingTV": {"No": "Không", "No internet service": "Không dùng Internet", "Yes": "Có"},
    "StreamingMovies": {"No": "Không", "No internet service": "Không dùng Internet", "Yes": "Có"},
    "Contract": {
        "Month-to-month": "Theo tháng",
        "One year": "Một năm",
        "Two year": "Hai năm",
    },
    "PaperlessBilling": {"No": "Không", "Yes": "Có"},
    "PaymentMethod": {
        "Bank transfer (automatic)": "Chuyển khoản tự động",
        "Credit card (automatic)": "Thẻ tín dụng tự động",
        "Electronic check": "Séc điện tử",
        "Mailed check": "Séc gửi bưu điện",
    },
}

BOOLEAN_FEATURES = ["SeniorCitizen"]


# --- 4. Khoảng giá trị của biến số, dùng để validate input ---
NUMERIC_RANGES = {
    "tenure": (0, 72),
    "MonthlyCharges": (0.0, 200.0),
    "TotalCharges": (0.0, 10000.0),
    "SeniorCitizen": (0, 1),
}


# --- 5. Giá trị mặc định lúc mới mở form ---
DEFAULT_VALUES = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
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
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0,
}


# --- 6. Mấy hồ sơ mẫu để demo/chấm thử cho nhanh ---
SAMPLE_PROFILES = {
    "Khách hàng trung thành": {
        "gender": "Female",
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
    "Khách hàng trung bình": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 840.0,
    },
    "Khách hàng nguy cơ cao": {
        "gender": "Female",
        "SeniorCitizen": 1,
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
}


# --- 7. Giá trị điền thay khi file CSV batch bị trống mấy cột này ---
CATEGORICAL_DEFAULTS = {
    "InternetService": "DSL",
    "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check",
}


# --- 8. Chia các trường trên form thành từng tab ---
FORM_GROUPS = {
    "Hợp đồng & Thanh toán": [
        "Contract",
        "PaymentMethod",
        "PaperlessBilling",
        "MonthlyCharges",
        "TotalCharges",
        "tenure",
    ],
    "Dịch vụ Internet": [
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ],
    "Điện thoại": ["PhoneService", "MultipleLines"],
    "Thông tin khách hàng": ["gender", "SeniorCitizen", "Partner", "Dependents"],
}


# --- 9. Mức rủi ro: (ngưỡng xác suất, nhãn, màu, mô tả) ---
RISK_BANDS = [
    (0.60, "Cao", "#e11d48", "Khách hàng có khả năng rời bỏ rất lớn, cần can thiệp ngay."),
    (0.30, "Trung bình", "#d97706", "Khách hàng có dấu hiệu rời bỏ, nên chủ động liên hệ."),
    (0.00, "Thấp", "#059669", "Khách hàng tương đối ổn định, tiếp tục chăm sóc định kỳ."),
]
