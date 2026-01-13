# Trợ lý Tra cứu Hành chính Agentic

Hệ thống RAG (Retrieval-Augmented Generation) thông minh với kiến trúc Agent sử dụng LangGraph, tự động định tuyến và chống ảo giác.

## 🏗️ Kiến trúc

```mermaid
graph LR
    A[User Query] --> B[Contextualize]
    B --> C[Router]
    C -->|vectorstore| D[Qdrant Hybrid Search]
    C -->|websearch| E[SearXNG]
    C -->|hybrid| F[Both]
    D & E & F --> G[Grader]
    G -->|relevant| H[Generator]
    G -->|not relevant| I{Retry?}
    I -->|yes| F
    I -->|no| J[No Info Response]
    H & J --> K[Answer + Citations]
```

## 🚀 Stack Công Nghệ

| Component | Technology |
|-----------|------------|
| **LLM** | Qwen2.5-7B (Ollama) |
| **Orchestration** | LangGraph |
| **Vector DB** | Qdrant (Hybrid Search) |
| **Embedding** | BGE-M3 (Dense + Sparse) |
| **Web Search** | SearXNG |
| **Chat Memory** | Redis |
| **Backend** | FastAPI |
| **Frontend** | Chainlit |

## 📁 Cấu Trúc Dự Án

```
local-rag/
├── docker-compose.yaml     # Orchestration
├── backend/
│   ├── main.py             # FastAPI endpoints
│   ├── core/
│   │   ├── config.py       # Environment config
│   │   ├── file_processor.py  # PDF/DOCX + dedup
│   │   ├── vector_store.py    # Qdrant hybrid
│   │   └── memory.py       # Redis chat history
│   ├── agent/
│   │   ├── state.py        # AgentState TypedDict
│   │   ├── graph.py        # LangGraph workflow
│   │   └── nodes/
│   │       ├── contextualize.py  # Query rewrite
│   │       ├── router.py         # Semantic routing
│   │       ├── retrieval.py      # Vector + Web
│   │       ├── grader.py         # Anti-hallucination
│   │       └── generator.py      # Answer + citations
│   └── prompts/
│       └── system.py       # System prompts
├── frontend/
│   └── chainlit_app.py     # Chat UI
└── searxng/
    └── settings.yml        # SearXNG config
```

## 🛠️ Cài Đặt

### Yêu Cầu
- Docker & Docker Compose
- Ollama với models: `qwen2.5:7b-instruct-q4_K_M`, `bge-m3`

### Cài Ollama Models
```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull bge-m3
```

### Chạy Hệ Thống
```bash
# Clone và chạy
cd local-rag
docker-compose up -d

# Truy cập
# - Frontend: http://localhost:8501
# - Backend API: http://localhost:8000
# - Qdrant UI: http://localhost:6333/dashboard
```

## 🎯 Tính Năng

### ✅ Semantic Router
- LLM phân tích ngữ nghĩa câu hỏi
- Tự động chọn: Vector Store / Web Search / Hybrid

### ✅ Hybrid Search (Dense + Sparse)
- BGE-M3 tạo 2 loại vector
- RRF fusion cho kết quả tốt hơn

### ✅ Anti-Hallucination
- Grader Node kiểm tra relevance
- Retry với query expansion
- Trả lời "không biết" khi không đủ thông tin

### ✅ Citation Enforcement
- Mọi câu trả lời có nguồn dẫn
- Format: `[Nguồn: Tên văn bản - Điều/Khoản]`

### ✅ Deduplication
- SHA256 hash check khi upload
- Không cho phép file trùng

## 📡 API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| POST | `/chat` | Chat với agent |
| POST | `/upload` | Upload PDF/DOCX |
| GET | `/history/{session_id}` | Lấy lịch sử chat |
| DELETE | `/history/{session_id}` | Xóa lịch sử |
| GET | `/documents/stats` | Thống kê vector DB |
| DELETE | `/documents/{hash}` | Xóa tài liệu |

## 📄 License

MIT
