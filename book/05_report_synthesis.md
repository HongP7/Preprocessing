# Báo cáo tổng hợp: Tiền xử lý dữ liệu Bảng và Văn bản

## 1. Tổng quan kiến trúc dự án & Nguyên tắc chống rò rỉ dữ liệu
* **Kho mã nguồn:** `https://github.com/HongP7/Preprocessing` | **GitHub Pages:** `https://HongP7.github.io/Preprocessing/`
* **Môi trường:** Python 3.13.9 (`.venv`), Jupyter Book / MyST CLI (`myst.yml`).
* **Nguyên tắc cốt lõi:** Chia tập huấn luyện và tập kiểm tra (`train_test_split`, phân tầng theo nhãn khi phân loại) **trước mọi bước học tham số tiền xử lý**. Các bước đánh giá CV đặt bộ tiền xử lý, vectorizer và selector bên trong pipeline để chúng chỉ `fit` trên fold train; resampling chỉ áp dụng trong train/fold train.

---

## 2. Phần (a) — Dữ liệu bảng (`scikit-learn/adult-census-income`)
* **Quy mô & Đặc điểm:** $32{,}561$ dòng, $15$ thuộc tính (biến mục tiêu `income` nhị phân `>50K` với tỷ lệ lớp dương khoảng $24.08\%$, xuất hiện giá trị thiếu $\ge 5\%$ ở các cột phân loại).
* **Khám phá dữ liệu (`01_EDA_tabular.ipynb`):**
  * Kiểm định phân phối chuẩn/bất chuẩn bằng D'Agostino-Pearson cho thấy các biến số lệch mạnh và không tuân theo phân phối chuẩn.
  * Tương quan Pearson/Spearman không tìm thấy cặp biến số nào có $|r|>0.9$. `education` và `education.num` có thể trùng lặp về ý nghĩa nhưng chỉ biến sau là số; cần cân nhắc chúng riêng khi mã hóa.
  * Phân tích giá trị thiếu bằng `missingno`, Little's MCAR và kiểm tra liên hệ giữa chỉ báo thiếu với biến quan sát. Do các cột thiếu là phân loại, phép Little trên mã hóa thứ tự chỉ có tính minh họa; notebook nêu rõ giả định và giới hạn suy luận MAR/MNAR.
* **Tiền xử lý, Chọn lọc đặc trưng & Mất cân bằng (`02_preprocessing_tabular.ipynb`):**
  * **Điền khuyết:** So sánh trung bình, trung vị, mode, k-NN ($k=3,5,10$) và MICE bằng RMSE trên mặt nạ MCAR nhân tạo 10% của thuộc tính số. Trong lần chạy hiện tại, mean cho RMSE thấp nhất trên mặt nạ mô phỏng; kết quả chi tiết nằm trong `df_imp`. Imputer vận hành được fit train rồi transform test.
  * **Ngoại lai:** So sánh IQR, Z-score, DBSCAN, Isolation Forest và LOF qua ma trận tương đồng Jaccard và kiểm định Kolmogorov-Smirnov (KS) trước/sau lọc ngoại lai.
  * **Chuẩn hóa & Mã hóa:** So sánh 5 phương pháp chuẩn hóa (kèm Levene's test và violin plot) và 5 kỹ thuật mã hóa phân loại (`OneHot`, `Ordinal`, `TargetEncoding_CV`, `Binary_HighCard`, `Frequency`) kèm đánh giá đa cộng tuyến qua VIF.
  * **Chọn lọc & Giảm chiều:** So sánh 5-fold macro-F1 trên mẫu train phân tầng 2.500 dòng theo số đặc trưng $k$ cho ANOVA F-test, Chi-square, MI, Random Forest, Gradient Boosting và RFE. Imputer, encoder, scaler và bộ chọn được fit riêng trong từng fold; PCA, t-SNE và UMAP dùng tập con train để trực quan hóa.
  * **Mất cân bằng lớp:** Đối chiếu `Baseline`, `SMOTE`, `ADASYN` và `RandomUnder` bằng Precision, Recall, macro-F1 và ROC-AUC trên test gốc; bảng `df_imbalance` chứa kết quả để nhận xét sự đánh đổi theo số liệu thực nghiệm.

---

## 3. Phần (b) — Dữ liệu văn bản (`fancyzhx/ag_news`)
* **Quy mô & Đặc điểm:** $120{,}000$ bản tin huấn luyện chia đều cho $4$ nhãn chủ đề ($30{,}000$ mẫu/lớp, tỷ lệ $25\%$ mỗi lớp), không có giá trị thiếu.
* **Khám phá dữ liệu (`03_EDA_text.ipynb`):**
  * Thống kê độ dài theo nhãn và Mann–Whitney U one-vs-rest có hiệu chỉnh Bonferroni lượng hóa khác biệt độ dài; TTR và top-50 từ mô tả độ phong phú từ vựng từng lớp.
  * Word cloud theo lớp và đồ thị Zipf log-log cho thấy cấu trúc tần suất từ; trên 5.000 hạng đầu, số mũ Zipf ước lượng là 0.9986 ($R^2=0.9885$).
* **Tiền xử lý & Biểu diễn (`04_preprocessing_text.ipynb`):**
  * Thí nghiệm dùng mẫu phân tầng 10.000 bản tin có seed cố định từ nguồn 120.000 mẫu; train/test được chia riêng trước khi fit.
  * Pipeline chuẩn hóa ghi nhận thay đổi từ vựng/độ dài. Word, sentence, character và BPE tokenization được so sánh bằng kích thước từ vựng, OOV và độ dài chuỗi.
  * So sánh stop-word removal bằng MI/Naive Bayes; Porter, Snowball và WordNet lemmatization bằng collision rate và 5-fold Logistic Regression.
  * BoW/TF-IDF với 1–3 gram và Word2Vec được đối chiếu qua số chiều, sparsity, cosine similarity và silhouette; TF-IDF cũng được trực quan hóa bằng t-SNE.
  * Phần nâng cao so sánh K-Means silhouette và Linear SVM 5-fold giữa TF-IDF và embeddings `all-MiniLM-L6-v2`. Kích thước các mẫu tính toán được ghi trong notebook để kiểm soát thời gian chạy.

---

## 4. Tổng hợp so sánh và bài học thiết kế pipeline

* **Dữ liệu thiếu:** RMSE trên MCAR nhân tạo chỉ có ý nghĩa cho thuộc tính số. Với trường phân loại, dùng chiến lược phù hợp kiểu dữ liệu (mode hoặc nhãn thiếu riêng) thay vì áp đặt khoảng cách số giả. Không đồng nhất cơ chế thiếu thật với mặt nạ MCAR mô phỏng; bảng `df_missingness_associations` và giả định của Little's test cần được đọc cùng nhau.
* **Mất cân bằng:** Chọn sampler dựa trên Precision/Recall/F1-macro/AUC đồng thời, không chỉ accuracy hay recall lớp dương. Test giữ nguyên phân bố tự nhiên và chỉ dùng một lần cho so sánh cuối.
* **Văn bản:** Chuẩn hóa mạnh có thể giảm nhiễu và vocabulary nhưng cũng xóa tín hiệu như số, hashtag hoặc từ chức năng. TF-IDF thường dễ truy nguyên qua từ/ngram; Word2Vec mean pooling và Sentence Transformer tạo biểu diễn dense, nhưng tăng chi phí và giảm khả năng giải thích trực tiếp. So sánh macro-F1 cùng silhouette, cosine, OOV và sparsity giúp phân biệt chất lượng phân loại với cấu trúc hình học.
* **Quy tắc chọn mô hình:** Ưu tiên kết quả CV train để chọn kỹ thuật; dùng test holdout gốc để báo cáo tổng quát hóa, không lặp điều chỉnh theo test. Các biến kết quả trong notebook (`df_imp`, `df_selection_cv`, `df_imbalance`, `df_tokenization`, `df_representation`, `df_classification`, `df_sentence_transformer`) là nguồn số liệu cho nhận xét định lượng.

---

## 5. Hạn chế & Hướng phát triển tiếp theo
* Một số thực nghiệm nặng trên dữ liệu bảng lớn (như LOF/DBSCAN, t-SNE/UMAP, VIF trên ma trận nhiều cột) được chạy trên tập con đại diện để tối ưu thời gian thực thi trên máy cá nhân; có thể mở rộng kiểm chứng toàn tập hoặc tinh chỉnh siêu tham số ở bước tiếp theo.
* Các bước WordNet và Sentence Transformer cần tải tài nguyên/mô hình công khai lần chạy đầu tiên; cần kết nối mạng khi build môi trường sạch. Kết quả đánh giá embedding dùng mẫu cố định có seed để giới hạn thời gian và bộ nhớ.
