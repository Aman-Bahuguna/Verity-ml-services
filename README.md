# Verity ML Service (`Verity-ml-services` v2.0)

FastAPI + ChromaDB Retrieval-Augmented Generation (RAG) & Academic Intelligence microservice for **Verity**.

## Core Optimizations & Capabilities

- **Vectorized `mmh3` + NumPy Embeddings & LRU Cache**: C-speed MurmurHash3 + `float32` L2-normalized vectors with bounded TTL/LRU query & study caches invalidated automatically on re-ingest or deletion.
- **Non-Blocking Async Execution**: CPU/disk/LLM tasks offloaded via `asyncio.to_thread` with per-`(userId, fileId)` locks and per-user sliding-window rate limiting (`429`).
- **Hybrid BM25 + Dense RRF + MMR Re-Ranking**: Combines ChromaDB cosine retrieval with BM25 lexical saturation, bigram phrase boosts, Reciprocal Rank Fusion (RRF), and Maximal Marginal Relevance ($\lambda=0.75$) diversification.
- **Table & Formula-Aware `.md` Extraction**: Preserves DOCX/PPTX tables in document order as Markdown pipe tables alongside `<!-- VERITY_PAGE: N -->` markers.
- **Rich Study & Evaluation Endpoints**:
  - Multi-file cross-document RAG (`POST /ask/multi`)
  - Real-time SSE token streaming (`POST /ask/stream`)
  - Adaptive 4-option MCQ quiz generator (`POST /quiz`)
  - Revision cheat-sheet, key takeaways & technical glossary (`POST /summarize`)
  - Question-bank auto-extractor & grounded solver (`POST /question-bank`)
  - Automated 6-metric RAG benchmark (`POST /evaluate`)
  - Answer helpfulness feedback & live telemetry (`POST /feedback`, `GET /metrics`)

## Endpoints

| Method & Path | Auth | Description |
| --- | --- | --- |
| `GET /health` | Public | Readiness & active provider status |
| `GET /metrics` | `X-Internal-API-Key` | Latency percentiles, cache hit rate, `no_match` & vector stats |
| `POST /convert` | `X-Internal-API-Key` | Magic-byte verified `.pdf`/`.docx`/`.pptx`/`.txt` -> `<!-- VERITY_PAGE: N -->` `.md` |
| `POST /ingest` | `X-Internal-API-Key` | Chunk, embed, and upsert page-anchored markdown into ChromaDB |
| `POST /analyze` | `X-Internal-API-Key` | Detect subject, purpose, and page-ranged topics |
| `POST /cards` | `X-Internal-API-Key` | Generate grounded Q&A study cards with `sourcePage` |
| `POST /quiz` | `X-Internal-API-Key` | Generate grounded 4-option MCQs with explanations & difficulty |
| `POST /summarize` | `X-Internal-API-Key` | Generate revision cheat-sheet, takeaways, glossary & study time |
| `POST /ask` | `X-Internal-API-Key` | Hybrid RRF+MMR grounded answer with `[p.N]` citations or `no_match` |
| `POST /ask/multi` | `X-Internal-API-Key` | Multi-file subject RAG citing `[FileName, p.N]` across learner files |
| `POST /ask/stream` | `X-Internal-API-Key` | Server-Sent Events (`text/event-stream`) grounded RAG streaming |
| `POST /question-bank` | `X-Internal-API-Key` | Extract exam questions and solve strictly from supporting files |
| `POST /evaluate` | `X-Internal-API-Key` | Compute Hit Rate, Citation Accuracy, Groundedness, Refusal & Latency |
| `POST /feedback` | `X-Internal-API-Key` | Record learner helpful/unhelpful rating |
| `DELETE /files/{fileId}?userId=...` | `X-Internal-API-Key` | Cascade delete a user's file vectors & invalidate cache |
