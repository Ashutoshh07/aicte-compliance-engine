import fitz
from arq.connections import RedisSettings
from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.db.models import AuditLog
from app.ml.gatekeeper import classify_submission
from app.rag.retriever import hybrid_search
from app.rag.auditor import evaluate_compliance
from app.api.schemas import AuditRequest


async def process_application_pdf(
    ctx: dict,
    job_id: str,
    file_path: str,
    institution_name: str,
    institution_type: str,
    location_category: str,
) -> dict:
    doc = fitz.open(file_path)
    extracted_pages = [page.get_text("text") for page in doc[:10]]
    full_text = "\n".join(extracted_pages).strip()[:6000]

    if len(full_text) < 30:
        return {
            "job_id": job_id,
            "status": "FAILED",
            "reason": "Uploaded PDF contains insufficient extractable text.",
        }

    gate_label, gate_conf = classify_submission(full_text)
    req = AuditRequest(
        institution_name=institution_name,
        institution_type=institution_type,
        location_category=location_category,
        submission_text=full_text,
    )
    chunks = await hybrid_search(ctx["db"], query=f"{institution_type} {location_category} {full_text[:1000]}", top_k=5)
    verdict = evaluate_compliance(req, chunks)

    ctx["db"].add(AuditLog(
        institution_name=institution_name,
        query_summary=f"[PDF JOB {job_id}] {full_text[:250]}",
        status=verdict.status,
        cited_clauses=", ".join(f"p.{c.page_number}" for c in verdict.citations),
        latency_ms=0.0,
        cache_hit=0,
    ))
    await ctx["db"].commit()

    return {
        "job_id": job_id,
        "status": "COMPLETED",
        "gatekeeper_label": gate_label,
        "gatekeeper_confidence": gate_conf,
        "verdict": verdict.model_dump(),
    }


async def startup(ctx: dict):
    ctx["db"] = AsyncSessionLocal()


async def shutdown(ctx: dict):
    await ctx["db"].close()


class WorkerSettings:
    functions = [process_application_pdf]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_url(settings.redis_url)
