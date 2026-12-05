# Tiền xử lý dữ liệu (Data Preprocessing)

- **Họ và tên:** <Điền Họ và tên của bạn>
- **MSSV:** <Điền MSSV của bạn>
- **Repository:** https://github.com/HongP7/Preprocessing
- **Jupyter Book (GitHub Pages):** https://HongP7.github.io/Preprocessing/

## Mô tả tập dữ liệu & Tài nguyên ngoài
- **Phần (a) - Dữ liệu bảng:** scikit-learn/adult-census-income trên Hugging Face (https://huggingface.co/datasets/scikit-learn/adult-census-income) — 32,561 dòng, 15 thuộc tính (6 thuộc tính số, 9 thuộc tính phân loại), có cột thiếu giá trị $\ge 5\%$ (workclass, occupation).
- **Phần (b) - Dữ liệu văn bản:** ancyzhx/ag_news trên Hugging Face (https://huggingface.co/datasets/fancyzhx/ag_news) — 120,000 mẫu huấn luyện, 4 nhãn chủ đề.

## Hướng dẫn cài đặt môi trường và build book
1. Tạo và kích hoạt môi trường ảo Python:
   ~~~powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ~~~
2. Cài đặt thư viện:
   ~~~powershell
   pip install -r requirements.txt
   ~~~
3. Khởi chạy / xem Jupyter Book:
   ~~~powershell
   jupyter-book start
   ~~~