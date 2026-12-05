from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import HfApi

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def find_hf_datasets(query: str, limit: int = 8) -> list[str]:
    """Tìm danh sách dataset_id có thật trên Hugging Face Hub theo từ khóa."""
    api = HfApi()
    items = api.list_datasets(search=query, sort="downloads", limit=limit)
    return [item.id for item in items]


def load_tabular_from_hf(
    dataset_id: str,
    split: str = "train",
    cache_name: str = "tabular_raw.csv",
) -> pd.DataFrame:
    """Tải dữ liệu bảng từ Hugging Face về data/raw/, chuẩn hóa NaN và kiểm tra điều kiện đề bài."""
    out_path = RAW_DIR / cache_name
    if not out_path.exists():
        ds = load_dataset(dataset_id, split=split)
        df = ds.to_pandas()
        df = df.replace(["?", "NA", "N/A", "Unknown", "unknown", "", " "], np.nan)
        df.to_csv(out_path, index=False)
    else:
        df = pd.read_csv(out_path)
        df = df.replace(["?", "NA", "N/A", "Unknown", "unknown", "", " "], np.nan)

    n_rows, n_cols = df.shape
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=["number"]).columns.tolist()
    missing_ratios = df.isna().mean()
    max_missing = float(missing_ratios.max()) if len(missing_ratios) > 0 else 0.0

    print(f"[Tabular] id={dataset_id} | shape={df.shape}, num={len(num_cols)}, cat={len(cat_cols)}, max_missing={max_missing:.2%}")
    print("Missing >= 5% cols:", missing_ratios[missing_ratios >= 0.05].to_dict())
    assert n_rows >= 10000, f"Cần >= 10000 dòng, hiện có {n_rows}"
    assert n_cols >= 10, f"Cần >= 10 thuộc tính, hiện có {n_cols}"
    assert len(num_cols) > 0 and len(cat_cols) > 0, "Cần có cả thuộc tính số và phân loại"
    assert max_missing >= 0.05, f"Cần ít nhất 1 cột có tỷ lệ thiếu >= 5%, hiện max={max_missing:.2%}"
    return df


def load_text_from_hf(
    dataset_id: str = "fancyzhx/ag_news",
    split: str = "train",
    cache_name: str = "text_raw.csv",
) -> pd.DataFrame:
    """Tải dữ liệu văn bản từ Hugging Face về data/raw/ và kiểm tra điều kiện đề bài."""
    out_path = RAW_DIR / cache_name
    if not out_path.exists():
        ds = load_dataset(dataset_id, split=split)
        df = ds.to_pandas()
        df.to_csv(out_path, index=False)
    else:
        df = pd.read_csv(out_path)

    n_rows = len(df)
    label_col = "label" if "label" in df.columns else df.columns[-1]
    n_labels = df[label_col].nunique()

    print(f"[Text] id={dataset_id} | shape={df.shape}, n_labels={n_labels}, label_col='{label_col}'")
    assert n_rows >= 10000, f"Cần >= 10000 mẫu, hiện có {n_rows}"
    assert n_labels >= 2, f"Cần >= 2 nhãn, hiện có {n_labels}"
    return df


if __name__ == "__main__":
    candidates = find_hf_datasets("census income", limit=8)
    print("Candidates:", candidates)
    loaded_tab = None
    for cand in candidates:
        try:
            df_try = load_tabular_from_hf(cand, split="train", cache_name="tabular_raw.csv")
            loaded_tab = (cand, df_try)
            break
        except Exception as e:
            print(f"Skip {cand}: {e}")

    df_txt = load_text_from_hf("fancyzhx/ag_news", split="train", cache_name="ag_news_train.csv")
    print("Tab result:", loaded_tab[0] if loaded_tab else None, "| Text rows:", len(df_txt))