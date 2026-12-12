from pydantic import BaseModel, Field
from typing import Literal


class AuditRequest(BaseModel):
    institution_name: str = Field(..., min_length=2)
    institution_type: str
    location_category: Literal["Metro", "Urban", "Rural"] = "Urban"
    submission_text: str = Field(..., min_length=15)


class ClauseCitation(BaseModel):
    page_number: int
    section_hint: str
    rule_summary: str


class ComplianceVerdict(BaseModel):
    status: Literal["COMPLIANT", "DEFICIENT", "NEEDS_CLARIFICATION"]
    summary: str
    deficiencies: list[str]
    recommendations: list[str]
    citations: list[ClauseCitation]
    confidence_score: float = Field(..., ge=0.0, le=1.0)


class AuditResponse(BaseModel):
    institution_name: str
    gatekeeper_label: str
    gatekeeper_confidence: float
    cache_hit: bool
    latency_ms: float
    verdict: ComplianceVerdict
