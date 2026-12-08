# 📉 ChurnPredict — Dự đoán khách hàng rời bỏ dịch vụ

Ứng dụng học máy end-to-end dự đoán **xác suất khách hàng rời bỏ dịch vụ (churn)** cho doanh
nghiệp viễn thông, sử dụng bộ dữ liệu **Telco Customer Churn** của IBM.

Hệ thống gồm:

- **Giao diện Streamlit** tiếng Việt: xem tổng quan, dự đoán một khách hàng, dự đoán hàng loạt
  từ CSV và phân tích yếu tố ảnh hưởng.
- **Mô hình scikit-learn** đóng gói trong một `Pipeline` duy nhất (tiền xử lý + phân loại).
- **FastAPI backend** cho phép tích hợp mô hình vào hệ thống khác.
- **Bộ test tự động** (pytest) cho model, API và cả 6 trang giao diện.

---

## 🏗 Kiến trúc hệ thống

```
Người dùng (trình duyệt)
        │
        ▼
Streamlit UI (5 trang)  ──(tuỳ chọn API_BASE_URL)──▶  FastAPI
        │                                                │
        └──────────────► src/prediction_service ◀────────┘
                                │
                     models/churn_full_pipeline.joblib
                     (ColumnTransformer + HistGradientBoosting)
```

Nếu biến môi trường `API_BASE_URL` không được đặt, Streamlit chạy **suy luận cục bộ** trực tiếp
trong tiến trình, không cần khởi động API. Nếu đặt `API_BASE_URL` mà API không phản hồi, ứng dụng
tự động quay về suy luận cục bộ và hiển thị cảnh báo.

---

## 🛠 Công nghệ sử dụng

| Thành phần | Phiên bản |
|---|---|
| Python | 3.14 |
| scikit-learn | 1.9.1 |
| pandas / numpy | 3.0.6 / 2.5.4 |
| Streamlit | 1.66.0 |
| FastAPI / Uvicorn | 0.162.2 / 0.54.0 |
| Plotly | 7.1.0 |

---

## ✨ Tính năng chính

1. **Tổng quan dữ liệu** — KPI tỷ lệ churn, biểu đồ theo hợp đồng, dịch vụ Internet và thâm niên.
2. **Dự đoán một khách hàng** — nhập 19 đặc trưng theo 4 nhóm, nhận xác suất churn, mức rủi ro,
   các yếu tố ảnh hưởng và gợi ý giữ chân.
3. **Dự đoán hàng loạt** — tải CSV, kiểm tra cấu trúc, chấm điểm tất cả khách hàng và xuất file kết quả.
4. **Phân tích yếu tố ảnh hưởng** — permutation importance toàn cục và tỷ lệ churn thực tế theo nhóm.
5. **Về dự án** — bài toán, dữ liệu, quy trình, kết quả thực nghiệm, giới hạn.
6. **REST API** — dự đoán đơn, dự đoán hàng loạt JSON, dự đoán từ file CSV.

---

## 📁 Cấu trúc thư mục

```
customer-churn-predictor/
├── app.py                     # Trang chủ Streamlit
├── pages/                     # 5 trang giao diện tiếng Việt
├── api/
│   ├── main.py                # FastAPI app
│   └── schemas.py             # Pydantic request/response
├── src/
│   ├── config.py              # Nhãn tiếng Việt, khoảng giá trị, hồ sơ mẫu
│   ├── artifact_loader.py     # Nạp model + metadata
│   ├── predictor.py           # Dự đoán, mức rủi ro, khuyến nghị
│   ├── prediction_service.py  # Kiểm tra dữ liệu + orchestration
│   ├── explainer.py           # Giải thích toàn cục & cục bộ
│   ├── inference_client.py    # Gọi API, fallback cục bộ
│   ├── validators.py          # Kiểm tra schema đầu vào
│   ├── loader.py              # Cache model/dữ liệu cho Streamlit
│   ├── helpers.py             # Định dạng hiển thị
│   └── ui_components.py       # Component giao diện
├── scripts/train_model.py     # Huấn luyện lại model
├── data/
│   ├── telco_churn.csv        # Dataset gốc (7.043 dòng)
│   └── sample_batch.csv       # 20 dòng mẫu để thử dự đoán hàng loạt
├── models/                    # Pipeline, danh sách đặc trưng, metadata
├── tests/                     # 41 test
├── docs/BAO_CAO.md            # Bản nháp báo cáo theo yêu cầu môn học
└── requirements.txt
```

---

## ✅ Yêu cầu hệ thống

- **Python 3.12+** (đã kiểm thử với Python 3.14)
- pip
- Không cần GPU

> ⚠️ Model được lưu bằng **scikit-learn 1.9.1**. Nếu dùng phiên bản khác, hãy cài đúng
> `requirements.txt` hoặc huấn luyện lại model (xem mục bên dưới).

---

## 🚀 Hướng dẫn chạy (Local)

### Bước 1 — Mở thư mục dự án

```bash
cd customer-churn-predictor
```

### Bước 2 — Tạo và kích hoạt môi trường ảo

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Windows (Git Bash):**
```bash
python -m venv .venv
source .venv/Scripts/activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> Nếu Windows báo `Python was not found; run without arguments to install from the Microsoft Store`,
> lệnh `python`/`py` đang trỏ tới alias giả của Microsoft Store. Hãy dùng đường dẫn Python thật, ví dụ
> `C:\Users\<tên>\AppData\Local\Python\bin\python3.14.exe -m venv .venv`, hoặc cài Python từ
> python.org và bật **Add Python to PATH**.

### Bước 3 — Cài đặt thư viện

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 4 — Chạy ứng dụng

```bash
streamlit run app.py
```

Mở trình duyệt tại **http://localhost:8501**.

### Bước 5 (tuỳ chọn) — Chạy FastAPI backend

Mở terminal thứ hai, kích hoạt lại môi trường ảo rồi chạy:

```bash
uvicorn api.main:app --reload
```

- API: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs

Để Streamlit gọi API thay vì chạy model cục bộ:

**Git Bash / macOS / Linux:**
```bash
export API_BASE_URL="http://127.0.0.1:8000"
streamlit run app.py
```

**PowerShell:**
```powershell
$env:API_BASE_URL="http://127.0.0.1:8000"
streamlit run app.py
```

**CMD:**
```cmd
set API_BASE_URL=http://127.0.0.1:8000
streamlit run app.py
```

---

## 🧪 Chạy kiểm thử

```bash
python -m pytest tests/ -q
```


Bộ test gồm:

| File | Nội dung |
|---|---|
| `tests/test_model_pipeline.py` | Artifact tồn tại, pipeline dự đoán đúng, hồ sơ nguy cơ cao > trung thành |
| `tests/test_schema_contract.py` | 19 đặc trưng khớp config, nhãn tiếng Việt đầy đủ, schema API |
| `tests/test_api.py` | Các endpoint, lỗi 400/422, file CSV |
| `tests/test_inference_client.py` | Gọi API và fallback cục bộ |
| `tests/test_app_pages.py` | Render cả 6 trang Streamlit không lỗi |

---

## 🔁 Huấn luyện lại mô hình

```bash
python scripts/train_model.py --overwrite
```

Script sẽ:

1. Đọc `data/telco_churn.csv`, làm sạch và chia train/test 80/20 (stratify).
2. Tinh chỉnh 3 mô hình bằng `GridSearchCV` (5-fold) và so sánh với baseline.
3. Chọn mô hình có ROC-AUC cross-validation cao nhất.
4. Chọn ngưỡng phân loại tối đa hoá F1 bằng dự đoán out-of-fold trên tập train.
5. Tính permutation importance và lưu metadata.
6. Lưu pipeline vào `models/churn_full_pipeline.joblib` và chạy smoke test.

Không dùng `--overwrite` thì script sẽ dừng nếu artifacts đã tồn tại (tránh ghi đè nhầm).
Dùng `--no-export` nếu chỉ muốn xem kết quả mà không ghi file.

---

## 🔌 API Endpoints

| Method | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/` | Thông tin service |
| GET | `/health` | Kiểm tra trạng thái |
| GET | `/metadata` | Thông tin mô hình, chỉ số, ngưỡng |
| POST | `/predict` | Dự đoán một khách hàng |
| POST | `/batch-predict` | Dự đoán danh sách JSON |
| POST | `/batch-predict-csv` | Dự đoán từ file CSV |

Ví dụ:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 190.0
  }'
```

Kết quả rút gọn:

```json
{
  "churn_probability": 0.7297,
  "will_churn": true,
  "risk_band": "Cao",
  "threshold": 0.32,
  "top_risk_factors": [
    {"feature": "tenure", "label": "Số tháng gắn bó", "contribution": 0.2176, "direction": "Tăng rủi ro"}
  ],
  "recommendations": ["..."]
}
```

---

## 📊 Dataset & Model

**Dữ liệu:** Telco Customer Churn (IBM Sample Data) — 7.043 dòng gốc, sau làm sạch còn **7.021**
khách hàng, **19 đặc trưng**, tỷ lệ churn **26,4%**.

**Mô hình được chọn:** Hist Gradient Boosting (`max_depth=3`, `max_iter=200`),
ngưỡng quyết định **0,32** (tối ưu F1 trên out-of-fold của tập train).

| Mô hình | CV ROC-AUC | Test ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Hist Gradient Boosting** | **0,8476** | 0,8395 | 0,6493 | 0,6678 | 0,5081 | 0,5771 |
| Random Forest | 0,8473 | 0,8419 | 0,6570 | 0,5338 | 0,7634 | 0,6283 |
| Logistic Regression | 0,8460 | 0,8397 | 0,6352 | 0,5061 | 0,7823 | 0,6146 |
| Dummy baseline | 0,5000 | 0,5000 | 0,2648 | 0,0000 | 0,0000 | 0,0000 |

Sau khi chọn ngưỡng 0,32, mô hình cuối đạt **ROC-AUC 0,8395 · Precision 0,537 · Recall 0,720 ·
F1 0,615** trên tập test (1.405 khách hàng).

**Đặc trưng quan trọng nhất** (permutation importance): `tenure` (0,079), `Contract` (0,070),
`InternetService` (0,042), `TotalCharges` (0,011), `PaymentMethod` (0,004).

---

## 📄 Định dạng CSV cho dự đoán hàng loạt

File cần 19 cột sau (giữ tên tiếng Anh như dữ liệu gốc):

```
gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines,
InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
MonthlyCharges, TotalCharges
```

- Cột `customerID` và `Churn` nếu có sẽ bị bỏ qua.
- Thiếu giá trị ở `InternetService`, `Contract`, `PaymentMethod` sẽ được điền mặc định kèm cảnh báo.
- Thiếu giá trị số sẽ được điền median bởi pipeline.
- File mẫu: `data/sample_batch.csv` hoặc nút **Tải file CSV mẫu** trên trang dự đoán hàng loạt.

---

## 🧯 Lỗi thường gặp

| Lỗi | Nguyên nhân / Cách xử lý |
|---|---|
| `ModuleNotFoundError: No module named 'streamlit'` | Chưa kích hoạt `.venv` hoặc chưa `pip install -r requirements.txt` |
| `python: command not found` / Microsoft Store | Dùng `python3.14` hoặc đường dẫn Python thật (xem Bước 2) |
| `_RemainderColsList` / lỗi khi nạp model | Phiên bản scikit-learn không khớp; cài đúng `requirements.txt` hoặc huấn luyện lại |
| `FileExistsError` khi huấn luyện | Artifacts đã tồn tại; thêm `--overwrite` hoặc chuyển file cũ đi |
| `Address already in use` | Cổng bận; đổi cổng: `streamlit run app.py --server.port 8502` |
| UI báo API không phản hồi | Chạy `uvicorn api.main:app --reload` hoặc bỏ `API_BASE_URL` |
| CSV báo "giá trị không hợp lệ" | Giá trị phân loại phải khớp đúng chuỗi trong danh sách cho phép |

---

## ⚠️ Giới hạn

- Dữ liệu là mẫu công khai của IBM, không phải dữ liệu thật của doanh nghiệp; kết quả mang ý nghĩa
  học thuật và minh hoạ quy trình.
- Dữ liệu mất cân bằng (26,4% churn): nên đọc ROC-AUC, PR-AUC, Recall, F1 thay vì chỉ accuracy.
- Chưa có dữ liệu theo thời gian nên mô hình không dự báo được *khi nào* khách hàng rời bỏ.
- Giải thích cục bộ dùng phương pháp ablation với giá trị tham chiếu, không phải SHAP.

---

## 📚 Báo cáo

Bản nháp báo cáo theo cấu trúc yêu cầu (Abstract, Introduction, Related works, Methods,
Experiments, Conclusion, References) nằm tại [`docs/BAO_CAO.md`](docs/BAO_CAO.md), đã điền sẵn
số liệu thực nghiệm thật từ `models/model_metadata.json`.

## 📜 Giấy phép

Dự án phục vụ mục đích học tập. Dữ liệu Telco Customer Churn thuộc IBM Sample Data Sets.
