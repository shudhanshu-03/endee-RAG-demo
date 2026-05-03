# Endee RAG Assistant — Python Knowledge Base Assistant

<p align="center">
  <img src="https://img.shields.io/badge/Endee-Vector%20DB-6366f1?style=flat-square&logo=database" alt="Endee">
  <img src="https://img.shields.io/badge/Gemini-2.0%20Flash-4285F4?style=flat-square&logo=google" alt="Gemini">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python" alt="Python">
</p>

A production-quality **Retrieval-Augmented Generation (RAG)** demo built with:

- **[Endee](https://github.com/shudhanshu-03/ENDEE)** — high-performance open-source vector database (HNSW index, int16 quantization, cosine similarity)
- **`sentence-transformers`** (`all-MiniLM-L6-v2`) — local 384-dim embeddings, no external embedding API needed
- **Google Gemini 2.0 Flash** (`google-genai` SDK v2) — LLM answer synthesis
- **Streamlit** — premium dark-mode UI with category filtering and chat history

---

## 🏗️ Architecture

```
User Query
    │
    ▼
[all-MiniLM-L6-v2]  ←── local embedding model (384-dim)
    │
    ▼
[Endee Vector DB]   ←── HNSW search over knowledge base (cosine, int16)
    │  returns top-k chunks (MessagePack binary decoded)
    ▼
[Gemini 2.0 Flash]  ←── synthesizes grounded answer from retrieved context
    │
    ▼
[Streamlit UI]      ←── displays answer + source chunks with category badges
```

### Key Design Decisions

| Component | Choice | Why |
|-----------|--------|-----|
| Embedder | `all-MiniLM-L6-v2` | Fast, local, no API cost, 384-dim fits int16 Endee index |
| Vector DB | Endee (HNSW + int16) | Purpose-built for AI retrieval, binary MessagePack responses |
| LLM | Gemini 2.0 Flash | Fast inference, generous free tier, `google-genai` v2 SDK |
| UI | Streamlit | Rapid prototyping with session state + category filters |

---

## 📁 File Structure

```
endee-rag-demo/
├── app.py              # Streamlit UI — search, filter, chat history
├── endee_client.py     # Hardened Python REST client for Endee HTTP API
├── ingest.py           # One-time script: embed knowledge base → Endee index
├── knowledge_base.txt  # 54+ chunks across 5 topic areas (pipe-delimited)
├── sample_data.txt     # Small fallback dataset for quick testing
├── requirements.txt    # Python dependencies
└── .env.example        # Environment variable template
```

---

## 🚀 Quick Start

### Prerequisites

- **Endee server** running on `localhost:8080`
  ```bash
  # Docker (recommended)
  docker run --ulimit nofile=100000:100000 -p 8080:8080 -v endee-data:/data \
    --name endee endee/endee:latest

  # Or native build (Linux/macOS)
  chmod +x ./install.sh ./run.sh
  ./install.sh --release --avx2
  ./run.sh
  ```
- **Python 3.8+**
- **Google Gemini API key** (free at [aistudio.google.com](https://aistudio.google.com))

### 1. Clone & Install

```bash
git clone https://github.com/shudhanshu-03/ENDEE.git
cd ENDEE/endee-rag-demo

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

Create a `.env` file in `endee-rag-demo/`:

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```

> **Note:** The `.env` file is git-ignored. Never commit your API keys.

### 3. Ingest Knowledge Base

```bash
python ingest.py
```

This script:
1. Connects to Endee and creates the `rag_demo_index` (384-dim, cosine, int16)
2. Embeds all 54+ chunks from `knowledge_base.txt` with `all-MiniLM-L6-v2`
3. Inserts vectors in batches of 20 with progress output

**Reset and re-ingest:**
```bash
python ingest.py --reset
```

**Use a custom knowledge base file:**
```bash
python ingest.py --kb my_docs.txt
```

### 4. Launch the App

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## 💡 Using the App

| Feature | Description |
|---------|-------------|
| **Search bar** | Ask any natural language question about vector DBs, RAG, or Endee |
| **k-slider** | Control how many chunks are retrieved from Endee (1–10) |
| **Category filter** | Filter retrieved chunks by topic: Endee, RAG, Vector DB, Algorithms, AI Concepts |
| **Source chunks** | Expand to see each retrieved chunk with similarity score and category badge |
| **Chat history** | All Q&A sessions persist in the sidebar for the current session |
| **Clear history** | Reset button in sidebar |

### Sample Queries

```
What is HNSW and how does it work?
How does RAG reduce hallucinations?
What quantization types does Endee support?
How do I deploy Endee with Docker?
What is the difference between dense and sparse vectors?
```

---

## 🔌 Endee Client (`endee_client.py`)

A hardened Python wrapper around the Endee HTTP API with:

- **Retry logic** — 3 attempts with exponential backoff (1s, 2s, 4s)
- **Timeouts** — 10s per request
- **MessagePack decoding** — Endee returns binary `msgpack` responses, not JSON
- **Error handling** — structured logging with clear failure messages

### API Methods

```python
from endee_client import EndeeClient

client = EndeeClient(base_url="http://localhost:8080")

client.is_alive()                            # bool health check
client.create_index("my_index", dim=384)     # create HNSW index
client.insert_vectors("my_index", vectors)   # batch insert
client.search("my_index", query_vec, k=5)    # kNN search
client.delete_index("my_index")              # drop index
client.list_indexes()                        # list all indexes
```

---

## 📚 Knowledge Base Format

`knowledge_base.txt` uses a simple pipe-delimited format:

```
# comment line — skipped
CATEGORY|Text content of this chunk
```

**Supported categories:** `endee`, `rag`, `vector_db`, `algorithms`, `ai_concepts`, `general`

Example:
```
endee|Endee is an open-source vector database written in C++, optimized for HNSW-based approximate nearest neighbor search.
rag|RAG (Retrieval-Augmented Generation) grounds LLM outputs in factual retrieved documents, reducing hallucinations.
algorithms|HNSW (Hierarchical Navigable Small World) builds a multi-layer graph structure for sub-linear ANN search.
```

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| `🔴 Endee Offline` in sidebar | Start Endee: `docker run -p 8080:8080 endee/endee:latest` |
| `No results returned` | Re-run `python ingest.py` to populate the index |
| `Gemini generation failed` | Check `GEMINI_API_KEY` in your `.env` file |
| `msgpack` import error | `pip install msgpack` |
| Unicode errors on Windows | Already fixed — `ingest.py` reconfigures stdout to UTF-8 |

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web UI framework |
| `sentence-transformers` | Local embedding model (`all-MiniLM-L6-v2`) |
| `torch` | Required by sentence-transformers |
| `google-genai` | Google Gemini 2.0 Flash SDK (v2) |
| `requests` | HTTP client for Endee API |
| `msgpack` | Decode Endee's binary search responses |
| `python-dotenv` | Load `.env` for API keys |

---

## 📄 License

This demo is part of the [Endee](https://github.com/shudhanshu-03/ENDEE) project and is licensed under the **Apache License 2.0**.
