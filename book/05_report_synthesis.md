# Báo cáo tổng hợp: Tiền xử lý dữ liệu Bảng và Văn bản

## 1. Tổng quan kiến trúc dự án & Nguyên tắc chống rò rỉ dữ liệu
* **Kho mã nguồn:** `https://github.com/HongP7/Preprocessing` | **GitHub Pages:** `https://HongP7.github.io/Preprocessing/`
* **Môi trường:** Python 3.13.9 (`.venv`), Jupyter Book / MyST CLI (`myst.yml`).
* **Nguyên tắc cốt lõi:** Chia tập huấn luyện và tập kiểm tra (`train_test_split`, phân tầng theo nhãn khi phân loại) **trước mọi bước học tham số tiền xử lý** (điền khuyết nâng cao, chuẩn hóa, mã hóa target/frequency, chọn lọc đặc trưng, cân bằng lớp, trích xuất TF-IDF/BoW). Mọi bộ biến đổi chỉ `fit` trên tập Train và `transform` trên tập Test.

---

## 2. Phần (a) — Dữ liệu bảng (`scikit-learn/adult-census-income`)
* **Quy mô & Đặc điểm:** $32{,}561$ dòng, $15$ thuộc tính (biến mục tiêu `income` nhị phân `>50K` với tỷ lệ lớp dương khoảng $24.08\%$, xuất hiện giá trị thiếu $\ge 5\%$ ở các cột phân loại).
* **Khám phá dữ liệu (`01_EDA_tabular.ipynb`):**
  * Kiểm định phân phối chuẩn/bất chuẩn bằng D'Agostino-Pearson cho thấy các biến số lệch mạnh và không tuân theo phân phối chuẩn.
  * Phân tích tương quan Pearson và Spearman giúp nhận diện cặp biến có quan hệ chặt/trùng lặp thông tin (như `education` và `education.num`).
  * Phân tích giá trị thiếu (`missingno`) và kiểm định Little's MCAR làm cơ sở lựa chọn chiến lược xử lý thiếu phù hợp.
* **Tiền xử lý, Chọn lọc đặc trưng & Mất cân bằng (`02_preprocessing_tabular.ipynb`):**
  * **Điền khuyết:** Đánh giá trên mặt nạ MCAR nhân tạo $10\%$ cho thấy **MICE (`IterativeImputer`)** đạt RMSE thấp nhất (~`0.9351`), vượt trội so với trung bình, trung vị, mode và k-NN cơ bản.
  * **Ngoại lai:** So sánh IQR, Z-score, DBSCAN, Isolation Forest và LOF qua ma trận tương đồng Jaccard và kiểm định Kolmogorov-Smirnov (KS) trước/sau lọc ngoại lai.
  * **Chuẩn hóa & Mã hóa:** So sánh 5 phương pháp chuẩn hóa (kèm Levene's test và violin plot) và 5 kỹ thuật mã hóa phân loại (`OneHot`, `Ordinal`, `TargetEncoding_CV`, `Binary_HighCard`, `Frequency`) kèm đánh giá đa cộng tuyến qua VIF.
  * **Chọn lọc & Giảm chiều:** Khảo sát đường cong điểm F1 qua 5-fold CV theo số lượng đặc trưng $k$ (MI, Random Forest, Gradient Boosting, RFECV) và trực quan hóa không gian 2D bằng PCA, t-SNE và UMAP.
  * **Mất cân bằng lớp:** Đối chiếu `Baseline`, `SMOTE`, `ADASYN` và `RandomUnder` trên tập Test gốc — các phương pháp lấy mẫu lại tăng `recall_1` cho lớp thiểu số nhưng làm giảm `precision_1`, phản ánh rõ sự đánh đổi giữa độ bao phủ và độ chính xác.

---

## 3. Phần (b) — Dữ liệu văn bản (`fancyzhx/ag_news`)
* **Quy mô & Đặc điểm:** $120{,}000$ bản tin huấn luyện chia đều cho $4$ nhãn chủ đề ($30{,}000$ mẫu/lớp, tỷ lệ $25\%$ mỗi lớp), không có giá trị thiếu.
* **Khám phá dữ liệu (`03_EDA_text.ipynb`):**
  * Độ dài ký tự trung bình khoảng $236.5$ (p95 $pprox 343$, tối đa $1{,}012$) và độ dài từ trung bình khoảng $37.8$ từ (p95 $pprox 53$, tối đa $177$).
  * Phân tích unigram/bigram và thống kê nhiễu thô cho thấy sự hiện diện đáng kể của ký tự đặc biệt ($99.86\%$), chữ số ($58.10\%$), khoảng trắng dư ($17.37\%$), ký tự/thẻ HTML ($4.37\%$) và URL/WWW ($1.54\%$).
* **Tiền xử lý & Biểu diễn (`04_preprocessing_text.ipynb`):**
  * Chuẩn hóa HTML escape, hạ chữ thường, làm sạch ký tự nhiễu, lọc stop-words và stemming nhẹ trên tập chia phân tầng.
  * So sánh 4 bộ biểu diễn (`BoW` và `TF-IDF` với unigram và 1-2 gram) trên `MultinomialNB`, `LogisticRegression` và `LinearSVC` qua 5-fold CV và tập Test: cấu hình **TF-IDF (1-2 gram) + LogisticRegression** đạt hiệu năng cao nhất (~`0.8996` macro F1 và ~`0.8998` accuracy trên tập Test).

---

## 4. Hạn chế & Hướng phát triển tiếp theo
* Một số thực nghiệm nặng trên dữ liệu bảng lớn (như LOF/DBSCAN, t-SNE/UMAP, VIF trên ma trận nhiều cột) được chạy trên tập con đại diện để tối ưu thời gian thực thi trên máy cá nhân; có thể mở rộng kiểm chứng toàn tập hoặc tinh chỉnh siêu tham số ở bước tiếp theo.
* Có thể bổ sung đánh giá thêm các mô hình phi tuyến/boosting mạnh hơn hoặc thử nghiệm embedding ngữ nghĩa cho dữ liệu văn bản.
