# Walmart Sales Forecasting

Dự báo doanh số tuần kế tiếp (`Weekly_Sales`) của từng cặp `Store–Dept`. Các quyết định thiết kế (bài toán, chia tập, metric, tiền xử lý, mô hình) nằm trong `../loading.md`.

## Môi trường

- Python 3.12.3 (đã chạy trên Windows 11).
- Thư viện đã ghim phiên bản trong `requirements.txt`.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Dữ liệu

Dữ liệu kaggle: https://www.kaggle.com/datasets/anggundwilestari/walmart-sales-forecasting

Bốn file CSV gốc đặt trong `../archive/` (cạnh thư mục `walmart_forecast/`):

- `train - Walmart Sales Forecast.csv`
- `test - Walmart Sales Forecast.csv`
- `features - Walmart Sales Forecast.csv`
- `stores - Walmart Sales Forecast.csv`

Đường dẫn khai báo trong `config.py`. Nếu để dữ liệu chỗ khác, sửa `ARCHIVE_DIR` ở đó.

## Chạy lại từ đầu

Chạy từ thư mục `walmart_forecast/`, theo thứ tự:

```
python scripts/run_eda.py
python scripts/run_experiments.py --refresh
python scripts/run_final_test.py
python scripts/run_analysis.py
pytest tests
```

| Script | Việc làm | Kết quả |
|---|---|---|
| `run_eda.py` | Mô tả dữ liệu, chia tập, độ phủ MarkDown | `outputs/tables/*.csv`, `outputs/figures/*.png` |
| `run_experiments.py` | Ghép bảng, chia theo thời gian, tạo đặc trưng, chọn cấu hình bằng MAE trên validation | `validation_results.csv`, `best_config.json`, `feature_list.csv`, `sample_counts_model.csv`, `naive_fallback_validation.csv` |
| `run_final_test.py` | Huấn luyện lại trên train + validation, đánh giá test nội bộ, lưu mô hình | `test_results.csv`, `naive_fallback_test.csv`, `models/*.joblib` |
| `run_analysis.py` | Tầm quan trọng đặc trưng (permutation), lỗi theo nhóm, biểu đồ dự đoán so với thực tế (dùng mô hình trong `models/`) | `permutation_importance.csv`, `error_by_group.csv`, các hình trong `outputs/figures/` |

Tùy chọn:

- `run_experiments.py --quick`: lưới tham số nhỏ để kiểm tra nhanh pipeline. Không dùng kết quả này cho báo cáo.
- `run_experiments.py --refresh`: dựng lại bảng đã lưu trong `data/processed/` (cần khi đổi `LAGS` hoặc `ROLL_WINDOWS`).
- `run_final_test.py --no-retrain`: chỉ huấn luyện trên train, không dùng validation.

## Tái hiện kết quả

- Seed cố định `SEED = 42` trong `config.py`; chạy lại với đúng phiên bản thư viện cho ra cùng kết quả.
- Mô hình lưu trong `models/` (mỗi file gồm mô hình và `Preprocessor` đã fit). Nạp lại và dự đoán trên test nội bộ cho cùng MAE với `test_results.csv`.
- Nạp mô hình cần chạy từ thư mục `walmart_forecast/` (hoặc thêm nó vào `sys.path`) vì file pickle tham chiếu `src.features.Preprocessor`, và cần cùng phiên bản scikit-learn (1.8.0).
- Đặc trưng lag/rolling được tính từ lịch sử doanh số, nên dự đoán cần bảng tạo bởi `src/data.py` (`prepare_model_table`).

## Các file lớn

`models/` và `data/processed/model_table.parquet` không đưa vào file zip nộp bài; tải tại: https://drive.google.com/drive/folders/1c6VGOwi5BsViQ6Sb2fn6JwwnwTXv3wiH?usp=sharing. Có thể tái tạo toàn bộ bằng các lệnh ở trên.

## Cấu trúc

```
config.py            đường dẫn, mốc chia tập, seed, đặc trưng, lưới tham số
src/data.py          đọc, ghép bảng, chia theo thời gian, kiểm tra
src/features.py      lag, rolling, đặc trưng lịch, tiền xử lý (fit trên train)
src/models.py        Naive baseline, Decision Tree, Random Forest, HistGradientBoosting
src/metrics.py       MAE, RMSE, WMAE
scripts/             run_eda, run_experiments, run_final_test, run_analysis
tests/               test_pipeline.py
data/processed/      bảng đã xử lý (tạo khi chạy)
models/              mô hình đã lưu (tạo khi chạy)
outputs/             bảng và hình (tạo khi chạy)
```
