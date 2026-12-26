# U-PIG RAG – tìm nguồn dẫn chứng cho kết quả quét

RAG đọc bằng chứng XAI của lần quét v7, tạo truy vấn theo đặc điểm của trang rồi tìm tài liệu liên quan. App hiện câu trích, bản dịch và đường dẫn nguồn trong **Giải thích kết quả**.

Điểm và kết luận do U-PIG cung cấp. RAG đọc kết quả đã lưu theo mã quét, không mở lại trang web. Phản hồi của máy chủ có thể chứa địa chỉ và nội dung trang. RAG chỉ đưa các số đo, mã dấu hiệu và từ khóa đã lọc vào bước tạo truy vấn cùng với chủ đề từ máy chủ.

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

Bản 3B tạo truy vấn, dịch câu trích và giải thích bằng chứng cho `/api/explain`. Bản 1.5B trả lời trên trang hỏi đáp.

### 3. Tạo kho tài liệu

Thư mục `data/` không nằm trong repo, nên lần đầu phải tự tạo. Cần có mạng:

```powershell
python scripts/build_kb.py cyber
python scripts/index_kb.py cyber
```

Lệnh đầu tải tài liệu, lệnh sau cắt thành đoạn và tạo chỉ mục tìm kiếm. Lần đầu sẽ tải thêm mô hình BGE-M3 từ Hugging Face.

### 4. Chạy dịch vụ

BEPBL6 bản mới gửi luôn dữ liệu quét trong yêu cầu (trường `scan`), nên RAG không cần gọi ngược về máy chủ. Chỉ khi máy chủ gửi riêng `case_id` mới cần đặt `UPIG_SCAN_BASE_URL` trong file `.env` ở thư mục gốc RAG. Giá trị là địa chỉ gốc của máy chủ chạy v7, không gồm `/api/v1`. Xem các biến trong `.env.example`. Nếu máy chủ yêu cầu khóa, dùng HTTPS và đặt thêm `UPIG_SCAN_API_KEY`.

```powershell
python scripts/run_chat_demo.py --port 8001
```

Mở <http://127.0.0.1:8001> và dán mã `scan_id` 32 ký tự của lần quét đã hoàn tất có XAI vào ô chat. Trang demo hiện tóm tắt XAI, truy vấn thực tế, bằng chứng và câu trích nếu có. Nhập một câu hỏi thông thường để dùng chế độ hỏi đáp. Lần đầu chạy sẽ tải thêm mô hình xếp hạng BGE reranker.

| Tuỳ chọn | Khi nào dùng |
| --- | --- |
| `--host 0.0.0.0` | Cho máy khác gọi vào, cần có `RAG_API_KEY` |
| `--device cpu` | GPU không đủ bộ nhớ |
| `--no-rerank` | Chỉ hỏi đáp. `/api/explain` sẽ không trả về câu trích nào |

Không ghi `--port` thì dịch vụ chạy ở cổng 6969.

## Nối với máy chủ U-PIG

RAG dùng `UPIG_SCAN_BASE_URL` để đọc kết quả quét. Chiều ngược lại, để app nhận nguồn tự động, cấu hình hiện có của BEPBL6 phải trỏ đến đúng dịch vụ RAG đang chạy.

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

Chỉ mục tạo ngày 22/12/2026, bỏ nguồn FCNB ngày 26/12/2026, có 719 đoạn, cắt từ 140 tài liệu. Bốn nguồn đầu viết cho người dùng thường và được tìm trước; bốn nguồn kỹ thuật chỉ dùng khi chúng không có câu đủ liên quan.

Câu trích không bao giờ có địa chỉ web hay email, và không khuyên người đọc sang trang hay công cụ khác để kiểm tra hoặc báo cáo (vd. IdentityTheft.gov, ReportFraud.ftc.gov, "search online", công cụ quét). Bộ lọc là `ELSEWHERE` trong `src/upig/explain/pipeline.py`; nó loại khoảng 80 trên 5.670 câu của kho.


| Nguồn | Nội dung | Tài liệu | Số đoạn |
| --- | --- | --- | --- |
| FTC (Mỹ) | Nhận diện lừa đảo, mã xác thực, giả danh, việc cần làm khi bị lừa | 11 | 45 |
| CFTC (Mỹ) | Lừa đảo qua ứng dụng nhắn tin | 1 | 3 |
| Cẩm nang Việt Nam | Eximbank, Cục An toàn thông tin (08/2024), Bộ Công an và Google (2025): Zalo, OTP, trang giả, trình báo | 3 | 57 |
| ESMA (EU) | Lừa đảo tiền số, việc cần làm sau khi lộ ví | 1 | 9 |
| OWASP | Hướng dẫn bảo mật web | 16 | 233 |
| NIST | Tiêu chuẩn xác thực, thuật ngữ, cách nhận ra email lừa đảo | 22 | 195 |
| MITRE ATT&CK | Kỹ thuật tấn công | 50 | 102 |
| CAPEC | Mẫu tấn công | 36 | 75 |

Hai cẩm nang của Cục An toàn thông tin và Bộ Công an là bản lưu trên trang của Sở Tư pháp Hà Tĩnh và Đại học Cần Thơ, vì không tải được từ trang của cơ quan phát hành. Các nguồn không phải của chính phủ Mỹ chỉ được trích câu ngắn kèm link gốc.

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
  "case_id": "0123456789abcdef0123456789abcdef",
  "language": "vi",
  "items": [
    {"id": "S1", "query": "Fake login pages steal passwords", "code": "credentials"}
  ],
  "scan": {"prediction": "PHISHING", "phishing_probability": 0.99, "threshold": 0.31, "xai": {"...": "..."}}
}
```

Thay mã minh họa bằng mã thật. `code` là mã dấu hiệu của BEPBL6. Không có `code` thì RAG đoán dấu hiệu theo từ trong câu hỏi. `scan` là kết quả quét đã lược bớt (BEPBL6 không gửi địa chỉ trang, link hay nơi biểu mẫu gửi tới). Không có `scan` thì RAG đọc lần quét theo `case_id` từ `UPIG_SCAN_BASE_URL`. Có thể gửi riêng `{"case_id":"<scan_id>"}` để RAG tự tìm nguồn cho trang. Các ID như `S1` và `A1` được giữ để gắn nguồn đúng vị trí. Nếu yêu cầu có `scan` hoặc mã quét nhưng không đọc được XAI, RAG trả `NO_CONTEXT`, không tìm theo câu chung. Chỉ khi không có cả hai mới chuyển sang tra cứu thủ công theo `items`.

Mỗi phần tử `items` trong kết quả có câu gốc (`quote`), bản dịch (`vi`), tên tài liệu (`title`), link (`url`) và `observed`: những gì lần quét ghi nhận trên chính trang này cho dấu hiệu đó, ví dụ `Trên trang này: nhắc tới mã OTP, ngân hàng; có 1 ô mật khẩu.`. Dòng này do code viết từ XAI, không qua LLM, nên hai trang cùng dấu hiệu vẫn khác nhau. `site_terms` là các từ của trang có trong câu trích. Dấu hiệu nào không có câu đủ liên quan thì bị bỏ qua. Bản dịch không đạt kiểm tra thì `vi` là `null`, chỉ còn câu gốc. BEPBL6 lấy câu trích, bản dịch, link và `observed`, rồi app hiện `observed` ngay dưới câu trích.

Hai trường bổ sung chỉ xem ở RAG:

- `queries` ghi câu thực tế gửi cho BGE-M3, mã bằng chứng, ID đích và cách tạo câu. `goal` là câu hỏi cố định của BEPBL6, `evidence` là câu hỏi đó cộng chi tiết của trang, `vi` là cùng câu hỏi bằng tiếng Việt để tìm trong cẩm nang Việt Nam, `llm` là câu Qwen viết lại (chỉ khi bật `EXPLAIN_REWRITE_QUERIES`).
- `analysis` chứa dữ liệu XAI có dấu và tóm tắt kết quả. Các điểm Shapley, IG và mức điều chỉnh từ ảnh được giữ riêng.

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

1. RAG đọc XAI từ trường `scan` của yêu cầu. Không có thì gọi `GET /api/v1/scans/{case_id}` trên máy chủ đã cấu hình và kiểm tra mã, trạng thái và XAI. Không gọi đường dẫn chờ giải thích vì BE có thể đang chờ chính RAG trả lời.
2. Với mỗi câu hỏi, RAG lấy bằng chứng của đúng dấu hiệu đó: từ khoá thấy trong phần trang của dấu hiệu (mã OTP, ngân hàng, Zalo, tên thương hiệu trong danh mục cục bộ) và các số đo liên quan (ô mật khẩu, biểu mẫu gửi sang máy chủ khác). Mỗi câu hỏi có ba truy vấn: câu hỏi cố định, câu hỏi đó cộng chi tiết của trang, và câu hỏi viết sẵn bằng tiếng Việt (`GOALS_VI`, `ADVICE_VI` trong `explain/context.py`) kèm từ của trang bằng tiếng Việt. Truy vấn tiếng Anh gần như không kéo được đoạn tiếng Việt lên. Mã nội bộ như `odd_tld` được đổi thành tiếng Anh thường dùng trong tài liệu trước khi tìm.
3. Với từng truy vấn, BGE-M3 mã hoá cả vector ngữ nghĩa và từ khoá. Qdrant tìm theo hai vector, RRF gộp hai bảng xếp hạng. Một câu chỉ được xét nếu nhắc đúng chủ đề của dấu hiệu (ví dụ dấu hiệu Telegram thì câu phải có WhatsApp, Telegram, ứng dụng nhắn tin…; lời khuyên thì phải có hành động như báo cáo, đổi mật khẩu, liên hệ). BGE reranker đọc câu kèm tên tài liệu và mục, chấm với câu hỏi cố định (phải từ 0,5) và với câu hỏi có chi tiết trang. Câu tiếng Việt được chấm với câu hỏi tiếng Việt, vì reranker cho điểm cao hơn hẳn khi hai bên cùng ngôn ngữ (một câu về Zalo/OTT được 0,38 với câu hỏi tiếng Anh, 0,72 với câu hỏi tiếng Việt). Với tài liệu PDF, chữ bị ngắt dòng giữa câu được nối lại, dòng mục lục và mẩu câu bị cắt bị bỏ, và "mục" là tiêu đề cùng dòng dẫn ngay phía trên câu (ví dụ "nạn nhân cần phải:") thay cho "Pages 11-12". Câu chứa từ của trang được cộng điểm, nên hai trang cùng dấu hiệu có thể nhận câu khác nhau. Trang không có gì riêng thì vẫn nhận câu như bản cũ.
4. Qwen dịch câu trích. RAG kiểm tra ngôn ngữ, độ dài và độ khớp với câu gốc. Dòng `observed` do code viết, không qua LLM.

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
| `UPIG_SCAN_BASE_URL` | trống | Địa chỉ gốc của máy chủ U-PIG v7 |
| `UPIG_SCAN_API_KEY` | trống | Khóa để RAG đọc lần quét nếu máy chủ yêu cầu |
| `EXPLAIN_LLM_MODEL` | `qwen2.5:3b-instruct` | Mô hình dịch câu trích (và viết lại truy vấn nếu bật) |
| `EXPLAIN_REWRITE_QUERIES` | `0` | `1` để Qwen viết lại truy vấn theo trang. Chậm hơn khoảng 8 giây, câu viết lại bị bỏ nếu làm mất từ của trang |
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
