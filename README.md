# AICTE Regulatory Compliance & Audit Engine

A multi-container AI/ML regulatory compliance platform that audits institutional infrastructure submissions and PDF mandatory disclosures against the **AICTE Approval Process Handbook (2024–2027)**.

## System Architecture

```text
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
