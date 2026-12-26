# RAG Comparison Bot

> Run four Retrieval-Augmented Generation (RAG) strategies on the same documents and question, then compare their answers, latency, token usage and cost side by side.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-0467DF)
![MySQL](https://img.shields.io/badge/Telemetry-MySQL-4479A1?logo=mysql&logoColor=white)



## Features

- **Four strategies:** Simple, Agentic, Graph and Vectorless RAG, plus a comparison mode that runs all of them.
- **Hybrid retrieval:** FAISS dense search and BM25 sparse search, merged with Reciprocal Rank Fusion and reranked by a cross-encoder.
- **Token streaming:** NDJSON streaming for single-strategy modes.
- **Telemetry:** latency, TTFT, end-to-end TTFT, TPS, throughput, tokens and estimated cost (USD and INR).
- **Multi-format ingestion:** PDF, DOCX, CSV, XLSX, XLSM, XLS, Markdown and TXT.
- **Live document management:** upload or delete files from the web UI, with automatic re-indexing.
- **Fault tolerance:** rate-limit and connection retries; one failed strategy does not stop a comparison.

## Architecture

```mermaid
flowchart TD
    UI[Web UI: index.html] -->|REST / NDJSON| API[FastAPI: main.py]
    UI -->|upload / delete| FILES[files.py]
    FILES --> DATA[(data/)]
    DATA --> IDX[FAISS + BM25 index]
    DATA --> TREE[Section / page tree]

    API --> S[Simple RAG]
    API --> A[Agentic RAG]
    API --> G[GraphRAG]
    API --> V[Vectorless RAG]

    IDX --> S
    IDX --> A
    IDX --> G
    TREE --> V
    V <-->|PDF page search| PI[PageIndex API]

    S --> LLM[Groq LLM]
    A --> LLM
    G --> LLM
    V --> LLM

    API --> DB[(MySQL: query_logs)]
    API --> LOG[log/log.md]
```

## RAG Strategies

| Mode | API value | Retrieval | Extra step | Model field |
|---|---|---|---|---|
| Simple | `simple_rag` | Hybrid + reranker, top 4 | None | `model_fast` |
| Agentic | `agentic_rag` | HyDE + hybrid + reranker, top 4 | Document list and keyword search tools | `model_fast` |
| Graph | `graph_rag` | Hybrid + reranker, top 4 | Document-to-entity graph (NetworkX) | `model_large` |
| Vectorless | `vectorless_rag` | PageIndex page search and/or local IDF-weighted term matching | Section/page tree, no embeddings | `model_fast` |
| Comparison | `comparison_rag` | All of the above | Runs in parallel and picks a winner | both |

### Agentic RAG

A fixed tool-augmented pipeline:

1. Calls `list_documents`, then `keyword_search` using the longest word in the query.
2. Generates a short hypothetical answer (HyDE) to improve dense retrieval.
3. Synthesizes the answer from the tool results and retrieved chunks.

The HyDE call is included in the reported tokens and cost.

### GraphRAG

For each query, capitalized terms are extracted from the retrieved chunks and linked to their source documents with `MENTIONS` edges. Up to 12 edges are added to the prompt alongside the text context. It is a lightweight, query-local graph.

### Vectorless RAG

- With `VECTORLESS_RETRIEVAL=pageindex`, PDFs are uploaded to PageIndex for page search. Other formats are searched locally.
- With `VECTORLESS_RETRIEVAL=local`, nothing is sent to PageIndex.
- If PageIndex is unavailable, retrieval falls back to local search.
- Only the most query-relevant window of each page is sent to the LLM.

### Winner selection

The successful result with the **lowest** score wins:

```text
score = 0.4 × latency_ms + 400 × cost_inr − 0.05 × min(answer_length, 1000)
```

This is a heuristic based on speed, cost and answer length. It does **not** measure factual accuracy or faithfulness.

## Retrieval Pipeline

```text
Query ──(optional HyDE)──► all-MiniLM-L6-v2 ──► FAISS (cosine) ──┐
  │                                                             ├─► RRF (k=60) ─► Cross-encoder ─► Top 4
  └────────────────────────────────────────────► BM25 ──────────┘
```

| Component | Detail |
|---|---|
| Chunking | 500 characters with 80 overlap |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, L2-normalized |
| Dense index | `faiss.IndexFlatIP` (exact search) |
| Sparse index | `BM25Okapi` |
| Fusion | `Σ 1 / (60 + rank)` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Candidate pool | `RERANK_POOL` (default 8) |

The index is held in memory. Embeddings are cached by chunk text, so re-indexing only encodes new chunks.

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI, Uvicorn, Pydantic |
| LLM | Groq (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) |
| Retrieval | FAISS, rank-bm25, sentence-transformers, PageIndex |
| Graph | NetworkX |
| Parsing | pypdf, python-docx, openpyxl, xlrd |
| Storage | MySQL, Markdown logs |
| Frontend | HTML, CSS, JavaScript |

## Getting Started

### Prerequisites

- Python 3.12+
- A [Groq API key](https://console.groq.com/keys)
- Optional: a PageIndex API key and a MySQL server

### Installation

```bash
git clone https://github.com/krishkydv77/RAG-Comparison-Bot.git
cd RAG-Comparison-Bot
```

Using **uv**:

```bash
uv sync
```

Or using **pip**:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Environment

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key

# Optional
PAGEINDEX_API_KEY=your_pageindex_api_key
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=rag_telemetry_db
```

### Run

```bash
uv run uvicorn main:app --reload
# pip users: uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>. Interactive API docs are at <http://127.0.0.1:8000/docs>.

The first start downloads the embedding and reranker models. The database and table are created automatically; if MySQL is unavailable, the app logs a warning and keeps working.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `GROQ_MODEL_FAST` | `openai/gpt-oss-20b` | Default model when a request names none |
| `HYDE_MODEL` | `openai/gpt-oss-20b` | Model used for HyDE |
| `REASONING_EFFORT` | `low` | `low`, `medium` or `high` |
| `MAX_ANSWER_TOKENS` | `700` | Completion limit, including reasoning tokens |
| `MAX_RATE_LIMIT_WAIT` | `60` | Longest wait (seconds) on a rate limit |
| `COMPARISON_PARALLEL` | `true` | Run strategies concurrently |
| `RERANK_POOL` | `8` | Candidates passed to the reranker |
| `VECTORLESS_RETRIEVAL` | `pageindex` | `pageindex` or `local` |
| `VECTORLESS_TOP_K` | `3` | Pages or sections to select |
| `VECTORLESS_PAGE_CHARS` | `1200` | Characters sent per page |
| `PAGEINDEX_CACHE` | `true` | Cache repeated page searches in memory |
| `PAGEINDEX_USD_PER_CREDIT` | `0.01` | Rate used for cost estimates |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `USD_TO_INR` | `85.0` | Exchange rate used for cost estimates |

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web UI |
| `POST` | `/api/ask` | Run a query and return the full result |
| `POST` | `/api/ask/stream` | Same, as an NDJSON stream |
| `GET` | `/api/files` | List documents |
| `POST` | `/api/files?overwrite=false` | Upload a document (multipart field `file`) |
| `DELETE` | `/api/files/{name}` | Delete a document |

### Request

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the return policy?", "mode": "simple_rag", "model_fast": "openai/gpt-oss-20b"}'
```

`mode` defaults to `comparison_rag`; unknown values are also treated as `comparison_rag`.

### Response fields

- **Single mode:** `mode`, `answer`, `sources`, `model`, `latency_ms`, `ttft_ms`, `e2e_ttft_ms`, `tps`, `throughput`, `input_tokens`, `output_tokens`, `cost_usd`, `cost_inr`.
- **Comparison mode:** `best_mode`, `answer`, `sources`, `comparison_table`, `total_latency_ms`, `total_cost_inr`.

### Stream events

Each line is a JSON object with `type` set to `token`, `done` or `error`. Comparison mode sends only the final event.

## Telemetry

| Metric | Meaning |
|---|---|
| `latency_ms` | Total time of the strategy |
| `ttft_ms` | Time to first visible token of the answer LLM call |
| `e2e_ttft_ms` | Time to first token including retrieval, HyDE and waits |
| `tps` | Output tokens per second during generation |
| `throughput` | Total tokens per second for the LLM call |
| `cost_usd` / `cost_inr` | Estimate from the rates in `telemetry/cost.py` |

Each request produces a report in the terminal and in `log/log.md`. Query results are also stored in the MySQL `query_logs` table. Comparison mode stores one row for the winning answer and total cost.

Parallel runs share local models and Groq rate limits, which can affect timings. For cleaner benchmarks, set `COMPARISON_PARALLEL=false`.

## Project Structure

```text
RAG-Comparison-Bot/
├── main.py               # FastAPI app and query routing
├── files.py              # Document upload, delete and re-index
├── db.py                 # MySQL persistence
├── logger.py             # Structured request reports
├── index.html            # Web UI
├── rag/
│   ├── rag.py            # Simple RAG
│   ├── agenticrag.py     # Agentic RAG
│   ├── graphrag.py       # GraphRAG
│   ├── vectorlessrag.py  # Vectorless RAG
│   ├── compersionrag.py  # Comparison and winner selection
│   ├── vector_store.py   # Chunking and hybrid retrieval
│   ├── loaders.py        # File parsers
│   └── llm.py            # Groq streaming client
├── telemetry/            # Latency and cost tracking
├── mcp/                  # Tools, in-process client and MCP server
├── data/                 # Knowledge base
├── requirements.txt
└── pyproject.toml
```


## Author

 [@krishkydv77](https://github.com/krishkydv77)
