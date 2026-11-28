# Portfolio ETL v3 – Alpaca cổ phiếu/ETF + Yahoo Finance ^VIX

## Chạy streamlit
## conda activate portfolio_etl
## python -m streamlit run myapp13.py

## Chạy demo
## conda activate portfolio_etl
## python -B reports/demo_data_lineage.py


## Thay đổi so với v2

- **Chỉ thay lớp nguồn dữ liệu** bằng `market_sources.py`: Alpaca lấy các mã cổ phiếu/ETF Mỹ (bao gồm SPY/QQQ/IWM); `yfinance` **chỉ gọi `^VIX`**, không dự phòng cho cổ phiếu.
- Không thay công thức tài chính hay bố cục 5 tab của `myapp13.py`.
- Giữ `data_pipeline.py` cho kiểm tra chất lượng, ghi log Raw → Clean → Formula, TTL 15/30 phút và nút Refresh.
- Giữ `storage.py` cho DuckDB + Parquet; khóa snapshot nay phân biệt **nguồn, feed và cách điều chỉnh** để không lẫn dữ liệu của các cấu hình.
- Bổ sung bảng quy tuyến nguồn và cột Source trong Data Audit trên dashboard.

## 1. Tạo môi trường (khuyến nghị tránh dùng Anaconda base)

```bash
conda create -n portfolio_etl python=3.12 -y
conda activate portfolio_etl
python -m pip install -r requirements.txt
python -m pip check
```

Các thư viện chính: `alpaca-py`, `yfinance`, `duckdb`, `pyarrow`, `pandas`, `numpy`, `scipy`, `streamlit`, `plotly`, `pytest`.

## 2. API key Alpaca

Đăng ký API key dữ liệu ở Alpaca. Không gửi key/secret vào ChatGPT, không đưa vào mã nguồn, GitHub, ảnh màn hình hoặc file nộp bài.

macOS / zsh – trong Terminal trước khi chạy Streamlit:

```bash
export ALPACA_API_KEY='YOUR_API_KEY'
export ALPACA_SECRET_KEY='YOUR_SECRET_KEY'
export ALPACA_DATA_FEED='iex'
export ALPACA_ADJUSTMENT='all'
```

Các biến `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` phải được thiết lập trong **Terminal chạy Streamlit**. Dùng `iex` nếu tài khoản chỉ có quyền IEX; `sip` chỉ khi có quyền SIP. IEX là giao dịch trên một sàn, **không đồng nhất** với dữ liệu tổng hợp SIP.

## 3. Kiểm thử và chạy

```bash
python -m pytest -v
python -m streamlit run myapp13.py
```

Dùng mặc định `AAPL,MSFT,NVDA`; chọn ngày bắt đầu đủ xa để có >=60 ngày lợi nhuận hợp lệ. Trong terminal tìm:

```text
[SOURCE] ALPACA symbols=AAPL,MSFT,NVDA,SPY,QQQ,IWM feed=iex adjustment=all
[SOURCE] YAHOO_FINANCE symbol=^VIX (only)
[SOURCE] HYBRID rows=... cols=... alpaca=6 yahoo_vix=1
[SUMMARY] raw_rows=... raw_cells=... usable=... missing=... invalid=...
[CACHE] HIT ...
[STORE] COMMITTED snapshot=...
```

Đây là ví dụ **mẫu log**, không phải kết quả tải đã xác nhận.

## 4. Kiểm toán dữ liệu

- Mở `Data Quality Audit — RAW vs CLEAN vs FORMULA` để xem tuyến nguồn, lỗi, giá RAW/CLEAN và dấu vết từng phép tính.
- Dữ liệu giá thiếu, không hợp lệ hoặc biến động lớn chưa xác minh được **giữ trong RAW/AUDIT**, nhưng **không tự động đưa vào công thức**.
- Các ngày giá thiếu không được tự điền để tạo lợi nhuận 0 giả.
- Kết quả xác minh bất thường từ nguồn độc lập **chưa tự động hóa**; nhãn FLAG chỉ là nghi vấn, không khẳng định giá sai.
- `^VIX` dùng giá chỉ số thô từ Yahoo, không dùng điều chỉnh cổ tức như cổ phiếu.
- Dữ liệu Alpaca `adjustment=all`, Yahoo `^VIX` không điều chỉnh; hai nguồn có lịch phiên và thời điểm công bố khác nhau. Bắt buộc kiểm tra số ngày ghép hợp lệ trước phân tích.

## 5. Cache, fallback, snapshot

- TTL dưới 60 giây tải: **15 phút**; >=60 giây: **30 phút**.
- Nút **Refresh Now** bỏ qua cache và thử cập nhật ngay.
- Chỉ lưu snapshot hợp lệ hoàn chỉnh; nếu bất kỳ nguồn dữ liệu bắt buộc nào bị thiếu toàn bộ, **không ghi đè snapshot cũ**.
- Khi API lỗi và có snapshot cùng khóa cấu hình, ứng dụng dùng bản cũ và báo trạng thái `STALE_FALLBACK` / `DISK_STALE_FALLBACK`.
- Thay feed `iex` → `sip` hoặc `adjustment=all` → `raw` làm thay đổi khóa cache/snapshot, tránh dùng nhầm bản khác phương pháp định giá.
- `market_store/` giữ dữ liệu qua khởi động lại; không đưa lên Git hoặc nộp bài kèm thông tin nhạy cảm.

## 6. Giới hạn

- Chưa thực hiện kiểm thử LIVE với API key Alpaca của bạn trong môi trường tạo file; hãy kiểm thử trên máy của bạn.
- Chưa có đối chiếu độc lập với nguồn thứ ba và chưa xác minh thủ công từng bất thường.
- Tính lợi nhuận năm vẫn dùng logic của bản v2; backtest vẫn mang tính minh họa và có look-ahead bias như mã gốc.
- `yfinance` chỉ được gọi khi `^VIX` là một thành phần được yêu cầu.
- Nếu VIX lỗi, cả batch sẽ không được công bố mới; fallback về snapshot hợp lệ gần nhất nếu có.

## 7. Nguồn tài liệu API

- https://alpaca.markets/sdks/python/api_reference/data/stock/requests.html
- https://alpaca.markets/sdks/python/api_reference/data/stock/historical.html
- https://alpaca.markets/sdks/python/market_data.html
