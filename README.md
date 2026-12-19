# U-PIG RAG – tìm nguồn dẫn chứng cho kết quả quét

Khi máy chủ U-PIG thấy một trang web đáng nghi, nó hỏi dịch vụ này: "dấu hiệu này có tài liệu nào nói tới không?". Dịch vụ tìm trong kho tài liệu an ninh mạng, trích đúng một câu cho mỗi dấu hiệu, dịch sang tiếng Việt và gửi kèm link gốc. App hiện các câu đó trong phần **Giải thích kết quả**.

Dịch vụ này không chấm điểm và không quyết định trang nào lừa đảo. Nó cũng không nhận địa chỉ hay nội dung của trang đang quét.

Ba phần của hệ thống:

| Repo | Việc |
| --- | --- |
| [UIPBL6](https://github.com/SongHao-afk/UIPBL6) | App Flutter |
| [BEPBL6](https://github.com/SongHao-afk/BEPBL6) | Máy chủ: mở trang, chấm điểm, viết giải thích |
| Repo này | Tìm và dịch nguồn dẫn chứng |

Không có dịch vụ này thì app vẫn quét được, chỉ thiếu phần nguồn dẫn chứng.

- [Chạy trên Kaggle](#chạy-trên-kaggle)
- [Chạy trên máy tính](#chạy-trên-máy-tính)
- [Nối với máy chủ U-PIG](#nối-với-máy-chủ-u-pig)
- [Kho tài liệu](#kho-tài-liệu)
- [API](#api)
- [Khi gặp lỗi](#khi-gặp-lỗi)
- [Dành cho người phát triển](#dành-cho-người-phát-triển)

## Chạy trên Kaggle

Dùng cách này nếu máy không có GPU. Cần hai file `RAGCLAUDE_Kaggle.ipynb` và `RAGCLAUDE_Kaggle.zip`. Hai file này không nằm trong repo, hãy hỏi nhóm.

1. Tạo một **Dataset riêng tư** từ `RAGCLAUDE_Kaggle.zip`, mở notebook rồi gắn dataset đó bằng **Add Input**.
2. Trong **Settings**, chọn GPU và bật **Internet**.
3. Trong **Add-ons → Secrets**, tạo `RAG_API_KEY` là một chuỗi ngẫu nhiên do bạn tự chọn, rồi bật cho notebook.
4. Bấm **Run All** và đợi ô cuối in ra dòng `RAG_EXPLAIN_URL=https://….trycloudflare.com`.

Ô cuối chạy mãi là bình thường, dừng ô đó là tắt dịch vụ. Một phiên dài nhất 12 giờ. Mỗi lần chạy lại thì link đổi, nên phải cập nhật `.env` của máy chủ.

## Chạy trên máy tính

Cần có Python 3.11 trở lên, [Ollama](https://ollama.com/download) và vài GB ổ đĩa trống cho mô hình. Nên có GPU NVIDIA. Không có GPU vẫn chạy được nhưng chậm.

### 1. Cài đặt

```powershell
git clone https://github.com/SongHao-afk/rag_PBL6.git
cd rag_PBL6
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Nếu có GPU, cài bản PyTorch hợp với CUDA của máy trước, theo [hướng dẫn của PyTorch](https://pytorch.org/get-started/locally/). Sau đó:

```powershell
pip install -r requirements.txt
pip install -e .
```

### 2. Tải mô hình ngôn ngữ

```powershell
ollama pull qwen2.5:3b-instruct
ollama pull qwen2.5:1.5b-instruct
```

Bản 3B dịch câu trích cho `/api/explain`. Bản 1.5B trả lời trên trang hỏi đáp.

### 3. Tạo kho tài liệu

Thư mục `data/` không nằm trong repo, nên lần đầu phải tự tạo. Cần có mạng:

```powershell
python scripts/build_kb.py cyber
python scripts/index_kb.py cyber
```

Lệnh đầu tải tài liệu, lệnh sau cắt thành đoạn và tạo chỉ mục tìm kiếm. Lần đầu sẽ tải thêm mô hình BGE-M3 từ Hugging Face.

### 4. Chạy dịch vụ

```powershell
python scripts/run_chat_demo.py --port 8001
```

Mở <http://127.0.0.1:8001> để hỏi thử, ví dụ "Trang đăng nhập giả mạo đánh cắp mật khẩu như thế nào?". Lần đầu chạy sẽ tải thêm mô hình xếp hạng BGE reranker.

| Tuỳ chọn | Khi nào dùng |
| --- | --- |
| `--host 0.0.0.0` | Cho máy khác gọi vào, cần có `RAG_API_KEY` |
| `--device cpu` | GPU không đủ bộ nhớ |
| `--no-rerank` | Chỉ hỏi đáp. `/api/explain` sẽ không trả về câu trích nào |

Không ghi `--port` thì dịch vụ chạy ở cổng 6969.

## Nối với máy chủ U-PIG

Sửa `.env` của BEPBL6 rồi khởi động lại máy chủ:

| Dịch vụ RAG chạy ở | `RAG_EXPLAIN_URL` | `RAG_EXPLAIN_API_KEY` |
| --- | --- | --- |
| Cùng máy với máy chủ | `http://127.0.0.1:8001` | Để trống |
| Máy khác cùng mạng | `http://<IP của máy chạy RAG>:8001` | Giống `RAG_API_KEY` |
| Kaggle | Link notebook in ra | Giống `RAG_API_KEY` trong Kaggle Secrets |

Với máy khác cùng mạng, tạo file `.env` ở thư mục gốc của repo này, rồi chạy lại dịch vụ với `--host 0.0.0.0`:

```dotenv
RAG_API_KEY=<chuỗi ngẫu nhiên do bạn tự chọn>
```

Kiểm tra bằng cách mở `<địa chỉ RAG>/api/health`. `ollama_ok` phải là `true` và `chunks` phải lớn hơn 0.

> **Đừng mở `run_chat_demo.py` ra Internet bằng cloudflared hay ngrok.** Dịch vụ không hỏi khoá khi yêu cầu đến từ chính máy đó, mà yêu cầu đi qua tunnel cũng được tính như vậy. Muốn có link công khai thì dùng notebook Kaggle, bản đó luôn hỏi khoá.

## Kho tài liệu

Chỉ mục tạo ngày 13/12/2026 có 605 đoạn, cắt từ 130 tài liệu:

| Nguồn | Nội dung | Số đoạn |
| --- | --- | --- |
| OWASP | Hướng dẫn bảo mật web | 233 |
| NIST | Tiêu chuẩn xác thực, thuật ngữ, cách nhận ra email lừa đảo | 195 |
| MITRE ATT&CK | Kỹ thuật tấn công | 102 |
| CAPEC | Mẫu tấn công | 75 |

Danh sách nguồn nằm trong `configs/sources.yaml`, cách cắt đoạn nằm trong `configs/rag.yaml`. Chi tiết từng nguồn, giấy phép và cách thêm tài liệu CISA bằng tay: [docs/KB_SOURCES.md](docs/KB_SOURCES.md).

Để cập nhật, **tắt dịch vụ trước** rồi chạy lại hai lệnh ở [bước 3](#3-tạo-kho-tài-liệu). Chỉ chạy `build_kb.py` thì chưa đủ, tài liệu mới chỉ được dùng sau khi chạy `index_kb.py`.

Thử tìm kiếm mà không cần mở trang web, cũng phải tắt dịch vụ trước:

```powershell
python scripts/search_kb.py "fake login page that steals passwords"
python scripts/ask_kb.py "Tên miền giả mạo là gì?" --no-llm
```

## API

| Đường dẫn | Dùng để |
| --- | --- |
| `GET /` | Trang hỏi đáp |
| `GET /api/health` | Trạng thái, số đoạn tài liệu, mô hình đã cài |
| `POST /api/ask` | Trả lời một câu hỏi, có trích nguồn |
| `POST /api/explain` | Tìm nguồn cho các dấu hiệu của một lần quét, BEPBL6 gọi đường dẫn này |

Máy khác gọi hai đường dẫn `POST` phải gửi header `X-API-Key`.

Yêu cầu mẫu cho `/api/explain`, tối đa 8 câu, mỗi câu dài 3–300 ký tự:

```json
{
  "schema_version": "upig-rag-request-v2",
  "case_id": "demo",
  "language": "vi",
  "items": [
    {"id": "S1", "query": "Fake login pages steal passwords"}
  ]
}
```

Mỗi phần tử `items` trong kết quả có câu gốc (`quote`), bản dịch (`vi`), tên tài liệu (`title`) và link (`url`). Dấu hiệu nào không có câu đủ liên quan thì bị bỏ qua. Bản dịch không đạt kiểm tra thì `vi` là `null`, chỉ còn câu gốc.

## Khi gặp lỗi

| Hiện tượng | Cách xử lý |
| --- | --- |
| `Collection 'upig_kb_cyber' not found` | Chưa có chỉ mục, chạy `python scripts/index_kb.py cyber` |
| `No processed documents for 'cyber'` | Chưa tải tài liệu, chạy `python scripts/build_kb.py cyber` |
| Báo thư mục Qdrant đang được dùng | Dịch vụ đang chạy. Tắt nó trước khi chạy `index_kb.py`, `search_kb.py` hoặc `ask_kb.py` |
| `Không gọi được LLM` | Mở Ollama, rồi kiểm tra đã tải đủ mô hình bằng `ollama list` |
| Có câu trích nhưng không có tiếng Việt | Tải `qwen2.5:3b-instruct`. Nếu đã có, bản dịch đó không đạt kiểm tra nên bị bỏ |
| Lỗi 401 `Thiếu hoặc sai X-API-Key` | Khoá ở hai bên phải giống hệt nhau |
| Lỗi 403 khi gọi từ máy khác | Đặt `RAG_API_KEY` trong `.env` rồi chạy lại dịch vụ |
| `CUDA out of memory` | Thêm `--device cpu`, hoặc tắt bớt chương trình đang dùng GPU |
| App không hiện nguồn dẫn chứng | Mở `/api/health` xem dịch vụ còn chạy không. Nếu dùng Kaggle, xem link trong `.env` của máy chủ có phải link mới nhất không |

## Dành cho người phát triển

### Cách `/api/explain` hoạt động

1. BGE-M3 mã hoá câu hỏi, Qdrant tìm theo cả nghĩa lẫn từ khoá, rồi gộp hai kết quả.
2. BGE reranker chọn đoạn sát nhất, rồi chọn một câu trong đoạn đó. Không câu nào đạt ngưỡng thì không trả về.
3. Qwen 3B chỉ dịch câu đã chọn. Bản dịch được kiểm tra ngôn ngữ, độ dài và độ khớp với câu gốc.

### Cấu trúc

```text
configs/                 Nguồn tài liệu, cách cắt đoạn, danh sách thương hiệu
docs/                    Kế hoạch và mô tả nguồn
scripts/                 Các lệnh chạy
src/upig/
  config.py              Đọc .env
  demo/                  Máy chủ FastAPI và trang hỏi đáp
  explain/               Xử lý /api/explain
  llm/                   Gọi Ollama, kiểm tra câu trả lời
  rag/                   Cắt đoạn, mã hoá, tìm kiếm, xếp hạng
  kb/                    Tải và chuẩn hoá tài liệu
  model/, xai/           Mô hình U-PIG v5 và phần giải thích mô hình
tests/                   Unit test
data/                    Tài liệu và chỉ mục, không đưa lên git
```

Các script `build_benign_url_list.py`, `benign_crawl_kaggle.ipynb` và `kaggle_prepare_zenodo_8041387.py` dùng để chuẩn bị dữ liệu huấn luyện. Chạy dịch vụ RAG không cần tới chúng.

### Cấu hình thường dùng

Đặt trong `.env`, không có thì dùng giá trị mặc định. Danh sách đầy đủ nằm trong `src/upig/config.py`.

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `RAG_API_KEY` | trống | Khoá cho máy khác gọi vào |
| `EXPLAIN_LLM_MODEL` | `qwen2.5:3b-instruct` | Mô hình dịch câu trích |
| `LLM_MODEL` | `qwen2.5:1.5b-instruct` | Mô hình trả lời câu hỏi |
| `OLLAMA_URL` | `http://localhost:11434` | Địa chỉ Ollama |
| `QDRANT_URL` | trống | Để trống thì lưu chỉ mục trong `data/qdrant` |
| `RETRIEVAL_TOP_K` | `4` | Số đoạn đưa cho mô hình khi hỏi đáp |

### Chạy test

```powershell
pip install -r requirements-dev.txt
pytest
```

Test không cần GPU, Ollama hay chỉ mục.

`.env` và `data/` đã nằm trong `.gitignore`. Đừng đưa khoá vào code hay README.

### Giới hạn

- Dịch vụ xử lý từng yêu cầu một, đủ cho demo chứ chưa dùng được cho nhiều người cùng lúc.
- Ngưỡng chọn câu trích mới chỉnh trên vài trường hợp, nên vẫn có câu chưa sát với dấu hiệu.
- Câu dịch do mô hình nhỏ tạo ra. Khi cần chính xác, hãy mở link và đọc câu gốc.
