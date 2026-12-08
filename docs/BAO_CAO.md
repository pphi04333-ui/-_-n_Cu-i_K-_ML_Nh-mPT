## Abstract

Việc khách hàng rời bỏ dịch vụ (customer churn) là một trong những vấn đề gây tổn thất lớn nhất của ngành viễn thông, nơi chi phí thu hút khách hàng mới cao hơn đáng kể so với chi phí giữ chân khách hàng hiện hữu. Nghiên cứu này xây dựng một hệ thống học máy hoàn chỉnh (end-to-end) để ước lượng xác suất một khách hàng viễn thông sẽ rời bỏ dịch vụ, sử dụng bộ dữ liệu công khai IBM Telco Customer Churn. Sau khi làm sạch, dữ liệu gồm 7.021 khách hàng được mô tả bởi 19 đặc trưng về nhân khẩu học, thời gian sử dụng, loại hợp đồng, các dịch vụ đã đăng ký và thanh toán. Bốn mô hình được so sánh bằng kiểm định chéo 5 lần phân tầng: mô hình cơ sở theo tỷ lệ lớp (prior baseline), hồi quy logistic, rừng ngẫu nhiên (random forest) và tăng cường độ dốc dựa trên histogram (histogram gradient boosting). Mô hình histogram gradient boosting đạt ROC-AUC kiểm định chéo cao nhất (0,8476) và được chọn làm mô hình cuối cùng. Ngưỡng quyết định 0,32 được tinh chỉnh trên dự đoán out-of-fold của tập huấn luyện nhằm tối đa hóa F1, giúp tăng recall trên tập test từ 0,508 lên 0,720 với cái giá là precision thấp hơn. Hệ thống cuối cùng đạt ROC-AUC 0,8395, PR-AUC 0,6493, F1 0,615 và recall 0,720 trên tập test. Phân tích permutation importance cho thấy thời gian sử dụng (tenure), loại hợp đồng và dịch vụ Internet là các yếu tố dự báo mạnh nhất. Mô hình được triển khai qua giao diện Streamlit tiếng Việt và dịch vụ FastAPI, đồng thời cung cấp cả giải thích toàn cục lẫn các yếu tố rủi ro của từng khách hàng. Kết quả khẳng định rằng gradient boosting kết hợp tinh chỉnh ngưỡng mang lại sự đánh đổi thực tế cho các chiến dịch giữ chân khách hàng, đồng thời cho thấy accuracy đơn thuần là thước đo gây hiểu nhầm trên dữ liệu churn mất cân bằng.
Từ khóa: khách hàng rời bỏ (customer churn), viễn thông, học máy, gradient boosting, mất cân bằng lớp, khả năng diễn giải mô hình, Streamlit, FastAPI.


---

## 1. Introduction

### 1.1 Bối cảnh

Trong thị trường viễn thông cạnh tranh, khách hàng có thể chuyển nhà mạng với chi phí thấp.
Chi phí thu hút khách hàng mới thường cao gấp nhiều lần chi phí giữ chân khách hàng hiện hữu,
nên việc nhận diện sớm khách hàng có nguy cơ rời bỏ (churn) mang lại giá trị kinh doanh trực
tiếp: doanh nghiệp có thể chủ động liên hệ, điều chỉnh giá, tặng gói dịch vụ hoặc cải thiện
chất lượng hỗ trợ trước khi khách hàng huỷ hợp đồng.

### 1.2 Vấn đề

Bài toán được phát biểu là phân loại nhị phân có giám sát: từ hồ sơ sử dụng dịch vụ của một
khách hàng, dự đoán xác suất khách hàng đó rời bỏ dịch vụ trong kỳ tiếp theo. Ba thách thức
chính là:

1. **Mất cân bằng lớp** — chỉ khoảng 26,4% khách hàng rời bỏ, nên accuracy dễ gây hiểu nhầm.
2. **Chi phí lỗi không đối xứng** — bỏ sót khách hàng sắp rời bỏ (false negative) tốn kém hơn
   việc liên hệ nhầm một khách hàng trung thành (false positive).
3. **Tính diễn giải** — bộ phận kinh doanh cần biết *vì sao* một khách hàng bị đánh dấu nguy cơ,
   không chỉ một con số xác suất.

### 1.3 Mục tiêu và đóng góp

Mục tiêu của dự án là xây dựng một pipeline học máy hoàn chỉnh, có thể tái lập và triển khai,
gồm: (i) so sánh các mô hình phân loại phổ biến, (ii) xử lý mất cân bằng và chọn ngưỡng quyết
định phù hợp chi phí kinh doanh, (iii) giải thích dự đoán ở cả cấp độ toàn cục và từng khách
hàng, và (iv) cung cấp giao diện tiếng Việt cùng REST API để sử dụng thực tế. Đóng góp chính là
một quy trình end-to-end có thể tái lập với kết quả thực nghiệm minh bạch, kèm phân tích rõ ràng
về đánh đổi precision–recall.

---

## 2. Related works

Dự đoán churn đã được nghiên cứu rộng rãi trong khai phá dữ liệu và học máy.

**Mô hình tuyến tính và mô hình cây.** Logistic regression là baseline kinh điển nhờ tính diễn
giải cao: hệ số của mô hình cho biết chiều tác động của từng đặc trưng. Tuy nhiên mô hình tuyến
tính hạn chế khi quan hệ giữa đặc trưng và churn có tương tác phi tuyến, ví dụ tác động của phí
hằng tháng thay đổi theo loại hợp đồng. Các mô hình dựa trên cây như Random Forest
(Breiman, 2001) nắm bắt được tương tác và ngưỡng phi tuyến mà không cần biến đổi đặc trưng thủ công.

**Gradient boosting.** Friedman (2001) giới thiệu gradient boosting như một phương pháp tối ưu
hoá hàm mất mát theo hướng gradient trong không gian hàm. Các cài đặt hiện đại như XGBoost,
LightGBM và histogram-based gradient boosting của scikit-learn xây dựng cây trên các histogram
của đặc trưng, cho độ chính xác cao trên dữ liệu dạng bảng với chi phí tính toán hợp lý. Trong
các nghiên cứu churn viễn thông, Ahmad và cộng sự (2019) báo cáo rằng các mô hình ensemble và
gradient boosting thường vượt trội so với mô hình tuyến tính trên dữ liệu lớn.

**Xử lý mất cân bằng.** Chien và cộng sự cùng nhiều tác giả cho thấy accuracy không phù hợp với
dữ liệu churn mất cân bằng; các thước đo như ROC-AUC, PR-AUC, recall và F1 phản ánh đúng hơn
năng lực mô hình. Hai hướng phổ biến là đặt trọng số lớp (`class_weight`) và điều chỉnh ngưỡng
phân loại sau khi huấn luyện. Cách thứ hai không thay đổi mô hình nhưng cho phép doanh nghiệp
chọn điểm cân bằng precision–recall theo chi phí chiến dịch giữ chân.

**Tính diễn giải.** Ngoài hệ số hồi quy, permutation importance (Breiman, 2001) đo mức giảm hiệu
năng khi xáo trộn một đặc trưng, còn SHAP (Lundberg & Lee, 2017) cung cấp đóng góp cục bộ có cơ
sở lý thuyết. Dự án này dùng permutation importance cho giải thích toàn cục và phương pháp
ablation với giá trị tham chiếu cho giải thích từng khách hàng, nhằm giữ hệ thống nhẹ và dễ
triển khai.

**Khoảng trống.** Phần lớn nghiên cứu tập trung vào chỉ số mô hình mà ít trình bày một hệ thống
hoàn chỉnh từ huấn luyện đến giao diện, API và kiểm thử tự động. Dự án này lấp phần đó bằng một
triển khai end-to-end có thể tái lập.

---

## 3. Methods

### 3.1 Dữ liệu

Bộ dữ liệu **Telco Customer Churn** (IBM Sample Data) gồm 7.043 khách hàng với 21 cột. Sau khi
loại `customerID`, loại bản ghi trùng và các dòng thiếu nhãn, còn **7.021 dòng**. Biến mục tiêu
`Churn` nhận giá trị `Yes`/`No`, được mã hoá thành 1/0. Tỷ lệ churn là **26,45%**.

| Nhóm đặc trưng | Các cột | Kiểu |
|---|---|---|
| Nhân khẩu | `gender`, `SeniorCitizen`, `Partner`, `Dependents` | phân loại / nhị phân |
| Thâm niên & hợp đồng | `tenure`, `Contract` | số / phân loại |
| Dịch vụ | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | phân loại |
| Thanh toán | `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` | phân loại / số |

`TotalCharges` chứa chuỗi rỗng ở một số khách hàng mới (`tenure = 0`); cột này được chuyển sang
kiểu số và giá trị thiếu được điền median bên trong pipeline.

### 3.2 Tiền xử lý

Toàn bộ tiền xử lý nằm trong một `Pipeline` của scikit-learn để bảo đảm không rò rỉ dữ liệu:

- **Biến số** (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`): điền median, sau đó
  chuẩn hoá bằng `StandardScaler`.
- **Biến phân loại** (15 cột): điền giá trị xuất hiện nhiều nhất, sau đó one-hot encoding với
  `handle_unknown="ignore"` để không lỗi khi gặp giá trị mới.
- Dữ liệu được chia **80% train / 20% test** với `stratify=y` và `random_state=42`.
  Kết quả: 5.616 dòng train, 1.405 dòng test.

### 3.3 Mô hình và tinh chỉnh

Bốn mô hình được đánh giá:

1. **DummyClassifier (prior)** — baseline, dự đoán theo tỷ lệ lớp.
2. **Logistic Regression** — `class_weight="balanced"`, tinh chỉnh `C ∈ {0.05, 0.1, 0.5, 1, 3}`.
3. **Random Forest** — 300 cây, `class_weight="balanced"`, tinh chỉnh `max_depth ∈ {6, 10, None}`
   và `min_samples_leaf ∈ {1, 3, 5}`.
4. **Hist Gradient Boosting** — tinh chỉnh `max_depth ∈ {3, 4, 6}` và `max_iter ∈ {200, 300}`.

Tinh chỉnh bằng `GridSearchCV` với `StratifiedKFold(5)` và thước đo **ROC-AUC**. Tiêu chí chọn mô
hình cuối là ROC-AUC cross-validation cao nhất; mô hình tốt nhất được đánh giá một lần trên tập
test.

### 3.4 Chọn ngưỡng quyết định

Với bài toán churn, ngưỡng 0,5 không nhất thiết tối ưu vì chi phí false negative cao hơn false
positive. Dự án dùng dự đoán **out-of-fold** trên tập train (5-fold) để chọn ngưỡng trong khoảng
0,20–0,80 sao cho F1 cao nhất. Ngưỡng chọn được là **0,32** (F1 out-of-fold = 0,6368). Tập test
không được dùng trong bước này, tránh rò rỉ dữ liệu.

### 3.5 Giải thích mô hình

- **Toàn cục:** permutation importance trên tập test, 10 lần lặp, thước đo ROC-AUC.
- **Cục bộ:** với từng khách hàng, thay lần lượt từng đặc trưng bằng giá trị tham chiếu
  (median với biến số, mode với biến phân loại) và đo mức thay đổi xác suất:
  `đóng góp = P(churn | hồ sơ) − P(churn | đặc trưng = giá trị tham chiếu)`.
  Giá trị dương nghĩa là đặc trưng đang đẩy rủi ro lên. Cách này không cần thêm thư viện và
  chạy nhanh với 19 đặc trưng.

### 3.6 Kiến trúc triển khai

- **Streamlit** (5 trang tiếng Việt): tổng quan, dự đoán đơn, dự đoán hàng loạt, phân tích yếu tố,
  thông tin dự án.
- **FastAPI**: `/predict`, `/batch-predict`, `/batch-predict-csv`, `/metadata`, `/health`.
- **Đóng gói:** pipeline được lưu bằng `joblib` kèm `model_metadata.json` (phiên bản thư viện,
  chỉ số, ngưỡng, importance, tham số tốt nhất) để tái lập và kiểm toán.
- **Kiểm thử:** 41 test pytest bao gồm cả render 6 trang giao diện.

---

## 4. Experiments

### 4.1 Thiết lập

- Môi trường: Python 3.14.7, scikit-learn 1.9.1, pandas 3.0.6, numpy 2.5.4.
- Chia dữ liệu cố định với `random_state = 42`.
- Tất cả mô hình dùng chung một preprocessor và cùng tập train/test.
- Mã nguồn huấn luyện: `scripts/train_model.py`.

### 4.2 So sánh mô hình

| Mô hình | CV ROC-AUC | Test ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Hist Gradient Boosting** | **0,8476** | 0,8395 | 0,6493 | 0,6678 | 0,5081 | 0,5771 |
| Random Forest | 0,8473 | 0,8419 | 0,6570 | 0,5338 | 0,7634 | 0,6283 |
| Logistic Regression | 0,8460 | 0,8397 | 0,6352 | 0,5061 | 0,7823 | 0,6146 |
| Dummy baseline | 0,5000 | 0,5000 | 0,2648 | 0,0000 | 0,0000 | 0,0000 |

*Bảng 1. Kết quả tại ngưỡng 0,5. Hist Gradient Boosting được chọn theo CV ROC-AUC.*

Nhận xét:

- Ba mô hình thực sự gần như tương đương về ROC-AUC (0,846–0,848), cho thấy trần hiệu năng của
  bộ dữ liệu này nằm quanh 0,84–0,85.
- Baseline chỉ đạt ROC-AUC 0,5 và F1 = 0, chứng minh rằng accuracy 0,735 của baseline là vô
  nghĩa: nó luôn dự đoán "không rời bỏ".
- Random Forest và Logistic Regression có recall cao hơn ở ngưỡng 0,5 nhờ `class_weight="balanced"`,
  trong khi Hist Gradient Boosting cho precision và accuracy cao hơn.

### 4.3 Kết quả sau khi chọn ngưỡng 0,32

| Thước đo | Giá trị |
|---|---|
| ROC-AUC | 0,8395 |
| PR-AUC | 0,6493 |
| Accuracy | 0,7616 |
| Precision | 0,5371 |
| Recall | 0,7204 |
| F1 | 0,6154 |

*Bảng 2. Hiệu năng mô hình cuối trên 1.405 khách hàng test.*

Ma trận nhầm lẫn:

|  | Dự đoán: Ở lại | Dự đoán: Rời bỏ |
|---|---|---|
| **Thực tế: Ở lại** | 802 (TN) | 231 (FP) |
| **Thực tế: Rời bỏ** | 104 (FN) | 268 (TP) |

So với ngưỡng 0,5, việc hạ ngưỡng xuống 0,32 giúp **giảm false negative từ 183 xuống 104** (giảm
43%) và tăng recall từ 0,508 lên 0,720, đổi lại false positive tăng từ 94 lên 231. Với chiến dịch
giữ chân, đánh đổi này hợp lý vì một cuộc gọi chăm sóc có chi phí thấp hơn nhiều so với mất một
khách hàng.

### 4.4 Tầm quan trọng đặc trưng

| Hạng | Đặc trưng | Permutation importance (mức giảm ROC-AUC) |
|---|---|---|
| 1 | `tenure` — số tháng gắn bó | 0,0787 |
| 2 | `Contract` — loại hợp đồng | 0,0697 |
| 3 | `InternetService` — dịch vụ Internet | 0,0421 |
| 4 | `TotalCharges` — tổng phí đã trả | 0,0110 |
| 5 | `PaymentMethod` — phương thức thanh toán | 0,0044 |
| 6 | `TechSupport` — hỗ trợ kỹ thuật | 0,0031 |

*Bảng 3. Top 6 đặc trưng quan trọng nhất.*

Phân tích theo nhóm dữ liệu:

- Hợp đồng **theo tháng** có tỷ lệ churn cao nhất; hợp đồng **hai năm** gần như ổn định.
- Khách hàng dùng **cáp quang (Fiber optic)** rời bỏ nhiều hơn DSL và nhóm không dùng Internet.
- Tỷ lệ churn giảm mạnh theo thâm niên: nhóm **0–6 tháng** cao nhất, nhóm trên 48 tháng thấp nhất.
- Thanh toán bằng **séc điện tử** đi kèm churn cao hơn thanh toán tự động.

### 4.5 Thảo luận

Kết quả cho thấy ba mô hình đều học được tín hiệu chính của dữ liệu, và khác biệt chủ yếu nằm ở
cách cân bằng precision–recall. Việc chọn Hist Gradient Boosting theo ROC-AUC là hợp lý về xếp
hạng rủi ro, nhưng nếu doanh nghiệp ưu tiên recall tuyệt đối thì Logistic Regression với trọng
số lớp là lựa chọn đơn giản và dễ giải thích hơn.

Một điểm đáng chú ý là **accuracy không phản ánh chất lượng mô hình** trong bài toán này: mô
hình cuối có accuracy 0,7616, thấp hơn cả baseline 0,7352 chỉ một chút, nhưng F1 cao hơn từ 0 lên
0,6154 và nhận diện được 72% khách hàng rời bỏ. Vì vậy báo cáo cần nhấn mạnh ROC-AUC, PR-AUC,
recall và F1.

### 4.6 Hạn chế của thực nghiệm

- Chỉ dùng một bộ dữ liệu công khai, không có kiểm chứng ngoài (external validation).
- Chưa hiệu chỉnh xác suất (probability calibration); xác suất có thể chưa phản ánh đúng tần suất
  thực tế.
- Chưa có dữ liệu chuỗi thời gian nên không mô hình hoá được thời điểm rời bỏ.
- Chưa thử XGBoost/LightGBM và chưa tối ưu siêu tham số bằng Bayesian search.
- Giải thích cục bộ dùng ablation, chưa so sánh với SHAP.

---

## 5. Conclusion

Nghiên cứu đã xây dựng thành công một hệ thống học máy end-to-end dự đoán khách hàng rời bỏ dịch
vụ viễn thông trên dữ liệu Telco Customer Churn. Hist Gradient Boosting được chọn sau khi so sánh
bốn mô hình, đạt ROC-AUC 0,8395 và PR-AUC 0,6493 trên tập test. Việc tối ưu ngưỡng quyết định
trên dự đoán out-of-fold giúp tăng recall từ 0,508 lên 0,720, phù hợp với mục tiêu giữ chân khách
hàng. Phân tích permutation importance xác định thâm niên, loại hợp đồng và dịch vụ Internet là
ba yếu tố dự báo mạnh nhất, thống nhất với phân tích tỷ lệ churn theo nhóm.

Hệ thống được triển khai với giao diện tiếng Việt và REST API, kèm 41 test tự động, cho thấy một
quy trình có thể tái lập từ dữ liệu thô đến sản phẩm. Hướng phát triển gồm: bổ sung dữ liệu hành
vi theo thời gian, thử các mô hình boosting nâng cao, hiệu chỉnh xác suất, và đánh giá hiệu quả
chiến dịch giữ chân bằng A/B testing.

---

## References

1. Ahmad, A. K., Jafar, A., & Aljoumaa, K. (2019). Customer churn prediction in telecom using
   machine learning in big data platform. *Journal of Big Data*, 6(1), 28.
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
3. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine.
   *The Annals of Statistics*, 29(5), 1189–1232.
4. IBM. (2019). *Telco Customer Churn — Sample Data Set*. IBM Watson Analytics.
   https://github.com/IBM/telco-customer-churn-on-icp4d
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions.
   *Advances in Neural Information Processing Systems*, 30.
6. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.
7. Verbeke, W., Martens, D., Mannaert, H., & Baesens, B. (2012). Building comprehensible customer
   churn prediction models with advanced rule induction techniques.
   *Expert Systems with Applications*, 39(3), 2354–2364.

---

## Phụ lục A — Cách tái lập kết quả

```bash
python scripts/train_model.py --overwrite
python -m pytest tests/ -q
```

Toàn bộ chỉ số trong báo cáo được đọc từ `models/model_metadata.json`, được sinh tự động bởi
script huấn luyện, nên có thể kiểm tra lại bất kỳ lúc nào.

## Phụ lục B — Gợi ý phân bổ trang cho bản PDF (≤ 25 trang)

| Mục | Số trang gợi ý |
|---|---|
| Abstract | 0,5 |
| Introduction | 3 |
| Related works | 3 |
| Methods | 5 |
| Experiments (kèm bảng, biểu đồ, ảnh giao diện) | 7 |
| Conclusion | 1,5 |
| References | 2 |
| Phụ lục | 2 |
| **Tổng** | **~24** |
