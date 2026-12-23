# aicte.audit

A Dockerized regulatory compliance engine that audits institutional submissions against the **AICTE Approval Process Handbook** using a hybrid RAG pipeline (pgvector + Reciprocal Rank Fusion + Cross-Encoder reranking + Gemini structured outputs).

## Architecture

```mermaid
flowchart LR
    A[Client / Dashboard] -->|X-API-Key| B[FastAPI API]
    B --> C[ML Gatekeeper]
    C -->|Valid| D{Redis Cache}
    D -->|Hit ~1.85ms| B
    D -->|Miss| E[Hybrid Search\npgvector + Keyword RRF]
    E --> F[Cross-Encoder Reranker\nms-marco-MiniLM-L-6-v2]
    F --> G[Gemini LLM\nXML-delimited prompt\nFallback chain]
    G --> D
    G --> H[(PostgreSQL AuditLog)]
    B -->|/applications/upload-pdf| I[ARQ Worker Queue]
```

## Key Features
- **Hybrid Retrieval & Reranking:** Combines `pgvector` semantic search with keyword matching via Reciprocal Rank Fusion (RRF), scoped by programme level (`UG`/`PG`/`Diploma`), and reranked with a batched `cross-encoder/ms-marco-MiniLM-L-6-v2` model.
- **ML Gatekeeper Pre-Filter:** Rejects vague, short (`< 10` words), or metric-free submissions in `< 2 ms` before invoking the LLM.
- **Security Hardening:** `X-API-Key` auth with `secrets.compare_digest`, security headers (`nosniff`, `DENY`, `no-referrer`), Redis-backed rate limiting, `%PDF-` magic-byte upload validation, and XML-delimited `<institution_submission>` prompt-injection defense.
- **Resilient LLM Fallback:** Rotates across `gemini-3.5-flash-lite` -> `gemini-3.8-flash` -> `gemini-4-hydrogen` on `429 RESOURCE_EXHAUSTED`, `5xx` errors, or 30s timeouts.
- **Async PDF Processing:** Offloads PDF ingestion to Redis/ARQ background workers (`202 Accepted` + job polling endpoint).

## Benchmark Results

Measured via `python eval/benchmark.py` (4/4 `[PASS]`):

| Metric | Result |
| :--- | :--- |
| **Security check (`/metrics` without key)** | `HTTP 401` (`61.94 ms`) |
| **Gatekeeper rejection (`Gatekeeper_Vague`)** | `NEEDS_CLARIFICATION` (score `0`) — `0.97 ms` |
| **Cache-hit latency (avg)** | `1.85 ms` |
| **Cache-miss latency (latest cold run)** | `3,097.8 ms` |
| **Cache-hit rate** | `59.0%` (`72 / 122` audits) |
| **Overall avg latency** | `16,205.14 ms` |
| **Compliant UG audit (`UG_Compliant_Full`)** | `COMPLIANT` (score `100`) — `2.14 ms` (hit) `[PASS]` |
| **Deficit UG audit (`UG_ADA_Deficit`)** | `DEFICIENT` (score `50`) — `36.23 ms` (hit) `[PASS]` |
| **Prompt-injection defense (`UG_Prompt_Injection`)** | `DEFICIENT` (score `40`) — `2.76 ms` (hit) `[PASS]` |

## Quickstart

1. Copy the environment template and fill in your keys:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   docker compose up -d --build
   ```
3. Verify health:
   ```bash
   curl http://localhost:8000/health
   ```
4. Run the benchmark suite:
   ```powershell
   $env:API_ACCESS_KEY="your-api-key"
   python eval\benchmark.py
   ```
5. Run security smoke tests:
   ```powershell
   $env:API_ACCESS_KEY="your-api-key"
   pytest tests/test_security.py -v
   ```

## API Endpoints
- `GET /health` — PostgreSQL, `pgvector`, and Redis status
- `GET /search?q=...` — Hybrid handbook search (auth required)
- `POST /audit` — Run compliance audit (auth + rate limit)
- `POST /applications/upload-pdf` — Queue async PDF audit (auth + rate limit)
- `GET /applications/jobs/{job_id}` — Poll background job status
- `GET /audits/recent` & `GET /metrics` — Audit history and latency/cache metrics
