from google import genai
from google.genai import types
from app.core.config import settings
from app.api.schemas import AuditRequest, ComplianceVerdict, ClauseCitation

MODEL_ID = "gemini-3.5-flash-lite"


def evaluate_compliance(req: AuditRequest, retrieved_chunks: list[dict]) -> ComplianceVerdict:
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        top_citations = [
            ClauseCitation(
                page_number=c["page_number"],
                section_hint=c["section_hint"] or "AICTE APH Provision",
                rule_summary=c["content"][:180] + "...",
            )
            for c in retrieved_chunks[:2]
        ]
        return ComplianceVerdict(
            status="NEEDS_CLARIFICATION",
            summary="GEMINI_API_KEY is not set in .env; returning retrieved regulatory clauses without LLM synthesis.",
            deficiencies=["LLM synthesis skipped because GEMINI_API_KEY is missing."],
            recommendations=["Add a valid GEMINI_API_KEY to .env and restart the api container."],
            citations=top_citations,
            confidence_score=0.5,
        )

    client = genai.Client(api_key=settings.gemini_api_key)

    context_blocks = [
        f"[Source {idx} | Page {c['page_number']} | {c['section_hint']}]\n{c['content']}"
        for idx, c in enumerate(retrieved_chunks, start=1)
    ]
    context_str = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are an official AICTE Regulatory Compliance Auditor.
Evaluate the institution's submission strictly against the retrieved AICTE Approval Process Handbook excerpts below.
Do not invent rules or numbers not supported by the excerpts. If critical figures needed to verify a rule are missing, mark status as NEEDS_CLARIFICATION.

Institution Name: {req.institution_name}
Institution Type: {req.institution_type}
Location Category: {req.location_category}
Submission Details: {req.submission_text}

Retrieved AICTE Handbook Excerpts:
{context_str}
"""

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ComplianceVerdict,
        ),
    )

    return ComplianceVerdict.model_validate_json(response.text)
