import os
import secrets
import time
import uuid
from fastapi import FastAPI, HTTPException, Depends, Query, UploadFile, File, Form, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text, func, select, desc
from arq import create_pool
from arq.connections import RedisSettings
from arq.jobs import Job
from app.core.config import settings
from app.core.cache import redis_client, make_cache_key, get_cached_json, set_cached_json
from app.db.session import engine, get_db
from app.db.models import AuditLog
from app.ml.gatekeeper import classify_submission
from app.rag.retriever import hybrid_search, retrieve_multi_query
from app.rag.auditor import evaluate_compliance
from app.api.schemas import AuditRequest, AuditResponse, ComplianceVerdict, ParameterCheck

app = FastAPI(title=settings.app_name)
UPLOAD_DIR = "/app/uploads"
MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000"],  # update with your domain in production
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(key: str = Security(api_key_header)):
    if not key or not secrets.compare_digest(key, settings.api_access_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


async def rate_limit(request: Request, limit: int = 10, window_sec: int = 60):
    client_ip = request.client.host if request.client else "unknown"
    key = f"rl:{client_ip}:{request.url.path}"
    count = await redis_client.incr(key)
    if count == 1:
        await redis_client.expire(key, window_sec)
    if count > limit:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    return FileResponse("app/static/index.html")


@app.get("/health")
async def health_check():
    status = {"api": "ok", "postgres": "down", "pgvector": "missing", "redis": "down"}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            status["postgres"] = "ok"
            ext = await conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
            version = ext.scalar()
            if version:
                status["pgvector"] = version
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database error: {e}")

    try:
        if await redis_client.ping():
            status["redis"] = "ok"
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Redis error: {e}")

    return status


@app.get("/search", dependencies=[Depends(verify_api_key)])
async def search_handbook(
    q: str = Query(..., min_length=3),
    top_k: int = Query(5, ge=1, le=10),
    db: AsyncSession = Depends(get_db),
):
    results = await hybrid_search(db, query=q, top_k=top_k)
    return {"query": q, "results": results}


@app.post(
    "/audit",
    response_model=AuditResponse,
    dependencies=[Depends(verify_api_key), Depends(rate_limit)],
)
async def audit_application(req: AuditRequest, db: AsyncSession = Depends(get_db)):
    t0 = time.perf_counter()

    gate_label, gate_conf = classify_submission(req.submission_text)
    is_too_short = len(req.submission_text.split()) < 10
    has_no_metrics = not any(ch.isdigit() for ch in req.submission_text)
    if is_too_short or has_no_metrics or (gate_label != "valid_compliance" and gate_conf >= 0.45):
        flag_reason = "no_metrics" if has_no_metrics else ("too_short" if is_too_short else gate_label)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        verdict = ComplianceVerdict(
            status="NEEDS_CLARIFICATION",
            compliance_score=0,
            summary=f"Submission flagged by ML pre-filter as '{flag_reason}'. Include specific land area, built-up area, intake, or faculty figures.",
            parameter_matrix=[
                ParameterCheck(
                    parameter="Input Completeness",
                    submitted_value=flag_reason,
                    required_norm="Quantitative institutional metrics",
                    status="FAIL",
                    clause_ref="ML Gatekeeper",
                )
            ],
            deficiencies=[f"Pre-audit classifier flagged input as: {flag_reason}"],
            recommendations=["Provide concrete institution metrics (land in acres, built-up area in sqm, sanctioned intake, faculty count)."],
            citations=[],
            confidence_score=gate_conf,
        )
        db.add(AuditLog(
            institution_name=req.institution_name,
            query_summary=req.submission_text[:300],
            status=verdict.status,
            cited_clauses="NONE (Gatekeeper Rejected)",
            latency_ms=latency_ms,
            cache_hit=0,
        ))
        await db.commit()
        return AuditResponse(
            institution_name=req.institution_name,
            gatekeeper_label=flag_reason,
            gatekeeper_confidence=gate_conf,
            cache_hit=False,
            latency_ms=latency_ms,
            verdict=verdict,
        )

    cache_key = make_cache_key("audit:v3", req.model_dump())
    cached = await get_cached_json(cache_key)
    if cached:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        verdict = ComplianceVerdict.model_validate(cached)
        db.add(AuditLog(
            institution_name=req.institution_name,
            query_summary=req.submission_text[:300],
            status=verdict.status,
            cited_clauses=", ".join(f"p.{c.page_number}" for c in verdict.citations),
            latency_ms=latency_ms,
            cache_hit=1,
        ))
        await db.commit()
        return AuditResponse(
            institution_name=req.institution_name,
            gatekeeper_label=gate_label,
            gatekeeper_confidence=gate_conf,
            cache_hit=True,
            latency_ms=latency_ms,
            verdict=verdict,
        )

    chunks = await retrieve_multi_query(
        db=db,
        submission_text=req.submission_text,
        institution_type=req.institution_type,
        location_category=req.location_category,
        per_query_k=2,
        max_total_chunks=8,
    )
    verdict_raw = evaluate_compliance(req, chunks)
    verdict_dict = verdict_raw.model_dump()

    await set_cached_json(cache_key, verdict_dict)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    db.add(AuditLog(
        institution_name=req.institution_name,
        query_summary=req.submission_text[:300],
        status=verdict_raw.status,
        cited_clauses=", ".join(f"p.{c.page_number}" for c in verdict_raw.citations),
        latency_ms=latency_ms,
        cache_hit=0,
    ))
    await db.commit()

    return AuditResponse(
        institution_name=req.institution_name,
        gatekeeper_label=gate_label,
        gatekeeper_confidence=gate_conf,
        cache_hit=False,
        latency_ms=latency_ms,
        verdict=verdict_dict,
    )


@app.post(
    "/applications/upload-pdf",
    status_code=202,
    dependencies=[Depends(verify_api_key), Depends(rate_limit)],
)
async def upload_application_pdf(
    institution_name: str = Form(...),
    institution_type: str = Form("Engineering and Technology"),
    location_category: str = Form("Urban"),
    file: UploadFile = File(...),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 10 MB limit.")

    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file header.")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    job_id = str(uuid.uuid4())
    saved_path = os.path.join(UPLOAD_DIR, f"{job_id}.pdf")

    with open(saved_path, "wb") as f:
        f.write(content)

    arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    await arq_pool.enqueue_job(
        "process_application_pdf",
        job_id,
        saved_path,
        institution_name,
        institution_type,
        location_category,
        _job_id=job_id,
    )
    await arq_pool.close()

    return {"job_id": job_id, "status": "QUEUED", "poll_url": f"/applications/jobs/{job_id}"}


@app.get("/applications/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
async def get_job_status(job_id: str):
    arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    job = Job(job_id, redis=arq_pool)
    status = await job.status()
    result = await job.result(timeout=0.1) if status.value == "complete" else None
    await arq_pool.close()
    return {"job_id": job_id, "queue_status": status.value, "result": result}


@app.get("/audits/recent", dependencies=[Depends(verify_api_key)])
async def get_recent_audits(limit: int = Query(8, ge=1, le=25), db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(select(AuditLog).order_by(desc(AuditLog.id)).limit(limit))).scalars().all()
    return [
        {
            "id": r.id,
            "institution_name": r.institution_name,
            "status": r.status,
            "cited_clauses": r.cited_clauses,
            "latency_ms": round(r.latency_ms, 1),
            "cache_hit": bool(r.cache_hit),
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/metrics", dependencies=[Depends(verify_api_key)])
async def get_metrics(db: AsyncSession = Depends(get_db)):
    total = (await db.execute(select(func.count(AuditLog.id)))).scalar() or 0
    hits = (await db.execute(select(func.sum(AuditLog.cache_hit)))).scalar() or 0
    avg_lat = (await db.execute(select(func.avg(AuditLog.latency_ms)))).scalar() or 0.0
    return {
        "total_audits": total,
        "cache_hits": int(hits),
        "cache_hit_rate": round((hits / total) * 100, 1) if total else 0.0,
        "avg_latency_ms": round(float(avg_lat), 2),
    }
