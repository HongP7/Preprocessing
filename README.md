# Tiền xử lý dữ liệu (Data Preprocessing)

- **Họ và tên:** Nguyễn Hồng Phúc
- **MSSV:** 22127333
- **Repository:** https://github.com/HongP7/Preprocessing
- **Jupyter Book (GitHub Pages):** https://HongP7.github.io/Preprocessing/

## Mô tả tập dữ liệu & tài nguyên ngoài
- **Phần (a) - Dữ liệu bảng:** [Adult Census Income](https://huggingface.co/datasets/scikit-learn/adult-census-income) — 32.561 dòng, 15 cột (6 số, 9 phân loại); `workclass` và `occupation` có hơn 5% giá trị thiếu.
- **Phần (b) - Dữ liệu văn bản:** [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) — 120.000 mẫu huấn luyện, 4 nhãn chủ đề.
- Dữ liệu được tải tự động từ Hugging Face vào `data/raw/`; dữ liệu thô không được commit lên Git.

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
3. Đăng ký kernel notebook từ môi trường `.venv`:
   ~~~powershell
   python -m ipykernel install --user --name preprocessing --display-name "Python (Preprocessing)"
   ~~~
4. Build toàn bộ book từ repository root:
   ~~~powershell
   jupyter-book build --html --execute --execute-parallel 1 --strict
   ~~~
   Lệnh build thực thi lần lượt các notebook, tải dữ liệu/model còn thiếu và dừng khi có lỗi.
5. Mở site tại đường dẫn build được CLI in ra (thường là `_build/html/`).