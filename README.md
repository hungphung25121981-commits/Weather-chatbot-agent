# Weather Chatbot Agent

Chatbot hỏi đáp và phân tích thời tiết xây dựng trên **LangChain** & **LangGraph**, tích hợp Guardrail ONNX chạy local, định tuyến model động theo độ phức tạp & ngân sách, bộ nhớ dài hạn theo người dùng bằng ChromaDB và dữ liệu thời tiết thời gian thực từ Open-Meteo.

---

## Tính năng chính

* **Guardrail ONNX local (`GuardrailMiddleware`)**: Phân loại câu hỏi trước khi gọi LLM (`0`: hợp lệ về thời tiết/địa điểm, `1`: ngoài chủ đề, `2`: prompt injection) bằng mô hình XLM-RoBERTa ONNX (`models/guardrail_onnx/model.onnx`).
* **Định tuyến model động (`DynamicRoutingMiddleware`)**:
  * Câu hỏi ngắn/đơn giản (`cost = 1`) → định tuyến sang `small_model` (mặc định Cohere `command-r7b-12-2024`).
  * Câu hỏi dài (`> 120` ký tự) hoặc chứa từ khóa phức tạp (`"so sánh"`, `"lịch trình"`, `"phân tích"`, `cost = 2`) → định tuyến sang `large_model` (Google Gemini), tự động hạ về `small_model` nếu gần chạm ngưỡng `max_budget`.
* **Bộ nhớ ngữ cảnh theo `user_id` (`MemoryMiddleware`)**: Lưu và truy vấn lịch sử hội thoại theo ngữ nghĩa bằng **ChromaDB** (`data/chroma_db`), tự động bỏ qua các lượt bị Guardrail/budget chặn.
* **Theo dõi & giới hạn ngân sách (`TelemetryMiddleware`)**: Đo latency, đếm số lượt gọi model và chặn phiên chạy khi vượt quá `max_budget`.
* **Công cụ thời tiết Open-Meteo (`WEATHER_TOOLS`)**:
  * `get_current_weather`: Thời tiết hiện tại (nhiệt độ, cảm giác như, độ ẩm, tốc độ gió, mã thời tiết WMO tiếng Việt).
  * `get_weather_forecast`: Dự báo theo ngày (1–7 ngày) kèm xác suất mưa.
  * Tích hợp `TTLCache` cho cả geocoding (`24h`) và dữ liệu thời tiết (`10 phút` mặc định).

---

## Cấu trúc thư mục

```text
Weather_Chatbot/
├── pyproject.toml
├── uv.lock
├── .env                          # Biến môi trường (không commit lên Git)
├── models/
│   └── guardrail_onnx/           # Tải từ DagsHub (không commit lên Git)
│       ├── model.onnx
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── data/                         # Dữ liệu runtime ChromaDB / SQLite (tự tạo)
└── src/
    └── weather_chatbot/
        ├── __init__.py           # Entrypoint CLI chat (`main`)
        ├── agent.py              # Khởi tạo agent (`build_weather_agent`)
        ├── config.py             # Cấu hình Pydantic Settings
        ├── middleware.py         # Guardrail, Memory, DynamicRouting, Telemetry
        └── tools.py              # Open-Meteo tools + TTLCache
```

---

## Yêu cầu hệ thống

* Python `>= 3.13`
* Trình quản lý gói [uv](https://docs.astral.sh/uv/)
* API key của **Cohere** và **Google Gemini**
* Bộ file model ONNX Guardrail (`model.onnx`, `tokenizer.json`, `tokenizer_config.json`) đặt tại `models/guardrail_onnx/`

---

## Cài đặt & Cấu hình

### 1. Clone repo và cài dependencies

```bash
git clone https://github.com/hungphung25121981-commits/Weather-chatbot-agent.git
cd Weather-chatbot-agent
uv sync
```

### 2. Tải mô hình Guardrail ONNX

Do file `model.onnx` có dung lượng lớn (~1.22 GB) nên được lưu trữ riêng trên DagsHub thay vì đưa trực tiếp lên GitHub. Hãy tải các file trong `guardrail_onnx` về đặt vào thư mục:

```text
models/guardrail_onnx/
├── model.onnx
├── tokenizer.json
└── tokenizer_config.json
```

*(Hoặc trỏ biến `guardrail_model_dir` trong `.env` tới thư mục chứa model của bạn.)*

### 3. Tạo file `.env`

Tạo file `.env` ở thư mục gốc dự án:

```env
small_model_api_key=your_cohere_api_key
large_model_api_key=your_google_api_key
large_model_name=gemini-2.5-flash
```

Các tùy chọn khác có thể ghi đè trong `.env` (xem đầy đủ trong `src/weather_chatbot/config.py`):

| Biến | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `small_model_name` | `bất kỳ model nào đó` | Tên model cho tác vụ nhẹ |
| `large_model_name` | `bất kỳ model nào đó` | Tên model  cho tác vụ phức tạp  |
| `max_budget` | `8` | Ngân sách tối đa cho mỗi lượt chạy agent |
| `weather_timeout_sec` | `5.0` | Timeout khi gọi Open-Meteo API (giây) |
| `weather_cache_ttl_sec` | `600` | Thời gian lưu cache thời tiết (giây) |
| `guardrail_model_dir` | `models/guardrail_onnx` | Đường dẫn thư mục model ONNX Guardrail |
| `chroma_persist_dir` | `data/chroma_db` | Đường dẫn lưu dữ liệu ChromaDB |
| `chroma_collection_name` | `weather_user_memory` | Tên collection ChromaDB |

---

## Chạy thử

Khởi chạy chatbot tương tác trong terminal:

```bash
uv run weather-chatbot
```

* Nhập `User ID` (hoặc nhấn `Enter` để dùng `default`).
* Gõ câu hỏi về thời tiết (ví dụ: *"Thời tiết Hà Nội hôm nay thế nào?"*, *"Hãy phân tích thời tiết Đà Nẵng 5 ngày tới"*).
* Gõ `exit`, `quit` hoặc `q` để thoát.

> **Lưu ý:** Ở lần chạy đầu tiên có lưu/truy vấn bộ nhớ ChromaDB, thư viện sẽ tự động tải embedding model mặc định (`all-MiniLM-L6-v2`, ~79 MB) về cache local (`~/.cache/chroma/`), cần có kết nối internet cho lần đầu này.

---

## Sử dụng trong code Python

Agent được thiết kế theo chế độ bất đồng bộ (`ainvoke` / `astream`):

```python
import asyncio
from langchain_core.messages import HumanMessage
from weather_chatbot.agent import build_weather_agent


async def run():
    agent = build_weather_agent()
    config = {"configurable": {"thread_id": "session-1", "user_id": "user-1"}}
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Thời tiết TP. Hồ Chí Minh hôm nay thế nào?")]},
        config=config,
    )
    print(result["messages"][-1].content)


asyncio.run(run())
```

---

