# P&N Lens — Bộ công cụ tìm kiếm sản phẩm & hình ảnh/video

Repo gộp hai công cụ tìm kiếm thị giác của hệ sinh thái **P&N**:

1. **`img-search/`** — Tìm kiếm sản phẩm theo hình ảnh (tách nền sản phẩm → quét Google Lens, 1688, Taobao, RedNote/Xiaohongshu, Douyin, Bing, Yandex → chấm `%` giống hình bằng DINOv2-small và cắt khung hình thật từ video).
2. **`footage-indexer/` (`fidx`)** — Đánh chỉ mục và tìm kiếm hình ảnh / cảnh quay video theo ngữ nghĩa chạy hoàn toàn local (`ffmpeg` + `OpenCV` + `CLIP ONNX`).

---

## Cấu trúc thư mục

```text
PN_LENS/
├── img-search/
│   ├── img-search.py          # CLI chính tìm mẫu sản phẩm từ ảnh / mã hàng
│   ├── img_search_sites.py    # Bộ quét đa nền tảng (Lens, 1688, Taobao, RedNote, Douyin...)
│   ├── img_search_vision.py   # Tách nền & chấm tương đồng DINOv2
│   ├── img_search_attrs.py    # Trích xuất thuộc tính hình ảnh sản phẩm
│   ├── queue_lock.py          # Khóa tệp an toàn khi chạy song song
│   ├── test_img_search.py     # Bộ test đơn vị
│   └── requirements.txt
└── footage-indexer/
    ├── src/footage_indexer/   # Gói Python `fidx` (ingest, scenes, clip, search, gallery...)
    ├── tests/                 # Bộ test pytest
    ├── pyproject.toml
    ├── fidx.yaml.example
    ├── .env.example
    └── AGENT_GUIDE.md
```

---

## 1. Cài đặt & sử dụng `img-search`

```bash
cd img-search
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

Chạy tìm kiếm theo ảnh:

```bash
python -X utf8 img-search.py --image "duong-dan/anh-san-pham.jpg" --hint "túi da hạt đen" --json
```

Chạy kiểm thử:

```bash
python -X utf8 test_img_search.py
```

> **Lưu ý bảo mật:** Không đưa file cookie đăng nhập (`cookies-*.txt`) hay dữ liệu sản phẩm nội bộ vào git. `.gitignore` đã chặn sẵn.

---

## 2. Cài đặt & sử dụng `footage-indexer` (`fidx`)

Yêu cầu cài sẵn `ffmpeg` trong `PATH` và Python `>= 3.10`.

```bash
cd footage-indexer
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -e ".[dev]"
```

Sao chép file cấu hình mẫu rồi chỉnh theo thư mục video của bạn:

```bash
copy fidx.yaml.example fidx.yaml
copy .env.example .env
```

Các lệnh cơ bản:

```bash
# Đánh chỉ mục thư mục video
fidx ingest "D:\path\to\videos"

# Tìm cảnh quay bằng mô tả tiếng Anh (CLIP local)
fidx search "close up leather stitching hand" --no-watermark
```

Chi tiết đầy đủ xem tại [footage-indexer/AGENT_GUIDE.md](footage-indexer/AGENT_GUIDE.md).
