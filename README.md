# AICTE Regulatory Compliance & Audit Engine

A multi-container AI/ML regulatory compliance platform that audits institutional infrastructure submissions and PDF mandatory disclosures against the **AICTE Approval Process Handbook (2024–2027)**.

## System Architecture

~~~text
Client / Workbench (HTML5 + CSS Grid + WebGL CRT Mainframe)
       │
       ▼
FastAPI Gateway (:8000)
  ├── 1. ML Input Gatekeeper (TF-IDF + Logistic Regression, <2 ms triage)
  ├── 2. Canonical SHA-256 Cache (Redis 7 — ~5.1 ms repeat audit hits)
  ├── 3. Two-Stage Hybrid Retrieval (PostgreSQL 17 + pgvector 0.8.7)
  │       ├── Stage 1: Reciprocal Rank Fusion (BAAI/bge-small-en-v1.5 HNSW + TSVECTOR GIN)
  │       └── Stage 2: Cross-Encoder Re-Ranking (cross-encoder/ms-marco-MiniLM-L-6-v2)
  ├── 4. Structured Regulatory Auditor (Gemini + strict Pydantic ParameterCheck schema)
  └── 5. Async PDF Disclosure Pipeline (202 Accepted → Redis Queue → ARQ Worker Pool)
~~~

## Measured Retrieval & Latency Benchmarks

Evaluated via `python -m scripts.evaluate_rag` across 8 regulatory test cases covering Administrative Area (ADA), Access & Circulation Area (ACA), FSI/land norms, laboratory sharing, faculty-student ratios, Extension of Approval (EoA), barrier-free infrastructure, and anti-ragging compliance:

| Metric | Measured Result |
| :--- | :--- |
| **Hit Rate@5 (Recall@5)** | **100.0% (8/8)** |
| **Mean Reciprocal Rank (MRR@5)** | **1.000** |
| **Two-Stage Retrieval p50 Latency** | **271.7 ms** |
| **Redis Cache Hit Latency** | **~5.1 ms** |
| **ML Gatekeeper Pre-Filter Latency** | **< 2.0 ms** |

## Key Features

- **Clause-Aligned PDF Ingestion (`scripts/ingest_handbook.py`):** Extracts text from the AICTE Approval Process Handbook PDF, repairs line-break hyphenations, strips running page headers, and chunks along statutory clause and sentence boundaries into 948 indexed provisions.
- **Parameter-by-Parameter Compliance Matrix:** Evaluates submissions against retrieved clauses and outputs a structured verdict (`COMPLIANT`, `DEFICIENT`, or `NEEDS_CLARIFICATION`), a `0–100` readiness score, a per-parameter `PASS`/`FAIL`/`UNVERIFIED` comparison table, remediation steps, and page-level citations.
- **Non-Blocking PDF Disclosure Audits:** Accepts PDF uploads via `POST /applications/upload-pdf` (`202 Accepted`), processes extraction and auditing asynchronously in a dedicated `ARQ` worker container, and exposes live job status via `GET /applications/jobs/{job_id}`.
- **Interactive Workbench & Clause Explorer (`app/static/index.html`):** Includes a Parameter Compliance Audit view with sample scenarios, an Async PDF Disclosure Queue, a Handbook Clause Explorer with query term highlighting and RRF/Cross-Encoder score inspection, a PostgreSQL Audit Telemetry log, and a WebGL CRT mainframe status terminal.
- **Automated CI Pipeline (`.github/workflows/ci.yml`):** Runs `pytest` on every push using ephemeral `pgvector` and `Redis` service containers.

## Quick Start

1. **Configure environment variables:**
   ~~~bash
   cp .env.example .env
   # Add your GEMINI_API_KEY inside .env
   ~~~

2. **Start the 4-container Docker Compose stack:**
   ~~~bash
   docker compose up --build -d
   ~~~

3. **Ingest and index the AICTE Approval Process Handbook:**
   ~~~bash
   docker compose exec api python -m scripts.ingest_handbook
   ~~~

4. **Open the application:**
   - **Compliance Workbench & Clause Explorer:** `http://localhost:8000/`
   - **Interactive OpenAPI / Swagger Docs:** `http://localhost:8000/docs`
   - **Live System Metrics:** `http://localhost:8000/metrics`

## Verification & Benchmarking

~~~bash
# Run offline RAG retrieval evaluation (Hit Rate@5, MRR@5, p50 latency)
docker compose exec api python -m scripts.evaluate_rag

# Run unit and integration test suite
docker compose exec api python -m pytest -v
~~~

## Project Structure

~~~text
aicte-compliance-engine/
├── app/
│   ├── api/            # Pydantic request/response & ParameterCheck schemas
│   ├── core/           # Settings & Redis SHA-256 canonical cache
│   ├── db/             # Async SQLAlchemy engine & PostgreSQL/pgvector models
│   ├── ml/             # TF-IDF + Logistic Regression input gatekeeper
│   ├── rag/            # Embedder, Hybrid RRF + Cross-Encoder retriever, Gemini auditor
│   ├── static/         # Single-page compliance workbench & WebGL CRT terminal
│   ├── workers/        # ARQ + Redis asynchronous PDF processing worker
│   └── main.py         # FastAPI endpoints & telemetry routes
├── scripts/
│   ├── ingest_handbook.py  # Sentence-aligned PDF parser & HNSW/TSVECTOR indexer
│   └── evaluate_rag.py     # Retrieval benchmark harness (Hit Rate@5 & MRR@5)
├── tests/              # Automated pytest suite
├── docker-compose.yml  # API, Worker, PostgreSQL (pgvector), and Redis services
└── Dockerfile          # Multi-stage Python 3.12 container image
~~~
