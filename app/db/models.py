from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, Float, Index, Computed
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import declarative_base
from pgvector.sqlalchemy import Vector

Base = declarative_base()


class HandbookChunk(Base):
    __tablename__ = "handbook_chunks"

    id = Column(Integer, primary_key=True, index=True)
    source_doc = Column(String(255), nullable=False, default="AICTE_APH_2024_2027")
    page_number = Column(Integer, nullable=False)
    section_hint = Column(String(255), nullable=True)
    content = Column(Text, nullable=False)
    embedding = Column(Vector(384), nullable=False)
    search_vector = Column(
        TSVECTOR,
        Computed("to_tsvector('english', coalesce(section_hint, '') || ' ' || content)", persisted=True),
    )
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_handbook_chunks_embedding_hnsw", "embedding", postgresql_using="hnsw", postgresql_ops={"embedding": "vector_cosine_ops"}),
        Index("ix_handbook_chunks_search_vector", "search_vector", postgresql_using="gin"),
    )


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    institution_name = Column(String(255), nullable=False)
    query_summary = Column(Text, nullable=False)
    status = Column(String(50), nullable=False)
    cited_clauses = Column(Text, nullable=True)
    latency_ms = Column(Float, nullable=False)
    cache_hit = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
