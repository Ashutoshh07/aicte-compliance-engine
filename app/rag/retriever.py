import re
from functools import lru_cache
from typing import List, Dict
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sentence_transformers import SentenceTransformer, CrossEncoder

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_embed_model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL_NAME)


def detect_programme_level(text_input: str, institution_type: str = "") -> str:
    """Detect whether the submission targets UG, PG, or Diploma level."""
    combined = f"{institution_type} {text_input}".lower()
    if any(k in combined for k in ["diploma", "polytechnic", "post diploma"]):
        return "diploma"
    if any(k in combined for k in ["postgraduate", "pg ", "m.tech", "mba", "mca", "m.e"]):
        return "pg"
    if any(k in combined for k in ["undergraduate", "ug ", "b.tech", "b.e", "degree"]):
        return "ug"
    return "general"


def apply_level_penalty(candidates: List[Dict], target_level: str) -> List[Dict]:
    """Penalise chunks that clearly belong to a different programme level."""
    for c in candidates:
        meta = f"{c.get('section_hint', '')} {c.get('content', '')[:180]}".lower()
        penalty = 0.0
        if target_level == "ug" and "diploma" in meta and "degree" not in meta and "ug" not in meta:
            penalty = 1.5
        elif target_level == "diploma" and ("under graduate" in meta or "b.tech" in meta) and "diploma" not in meta:
            penalty = 1.5
        c["rerank_score"] = round(float(c.get("rerank_score", 0.0)) - penalty, 4)

    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)


def build_scoped_facet_queries(
    submission_text: str,
    institution_type: str,
    location_category: str,
) -> List[str]:
    """Deterministic multi-query facet decomposition anchored to programme level."""
    level = detect_programme_level(submission_text, institution_type)
    level_label = {
        "ug": "undergraduate degree (UG)",
        "pg": "postgraduate (PG)",
        "diploma": "diploma polytechnic",
        "general": "",
    }[level]

    base = f"{level_label} {institution_type} {location_category}".strip()
    t = submission_text.lower()
    queries: List[str] = []

    if re.search(r"\b(land|acre|fsi|far|built[- ]up)\b", t):
        queries.append(f"{base} minimum land area FSI built-up area norms")
    if re.search(r"\b(ada|administrative area)\b", t):
        queries.append(f"{base} minimum administrative area ADA sqm norm")
    if re.search(r"\b(ina|instructional area|classroom|lab|workshop)\b", t):
        queries.append(f"{base} minimum instructional area INA sqm norm")
    if re.search(r"\b(ama|amenities|aca|circulation)\b", t):
        queries.append(f"{base} amenities area AMA and access circulation area ACA norms")
    if re.search(r"\b(faculty|ratio|1:\d+|intake)\b", t):
        queries.append(f"{base} faculty to student ratio cadre norm approved intake")
    if re.search(r"\b(ramp|lift|accessible|barrier[- ]free|washroom)\b", t):
        queries.append(f"{base} barrier-free environment ramps lifts accessible washrooms")

    if not queries:
        queries.append(f"{base} {submission_text[:200]}")

    return queries


async def hybrid_search(
    db: AsyncSession,
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    target_level: str = "general",
) -> List[Dict]:
    """Two-stage Hybrid Search (pgvector + PostgreSQL FTS via RRF) + Cross-Encoder reranking."""
    embed_model = get_embed_model()
    q_vec = embed_model.encode(query, normalize_embeddings=True).tolist()
    q_vec_str = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"

    sql = text("""
        WITH vector_search AS (
            SELECT
                id,
                page_number,
                section_hint,
                content,
                ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:qvec AS vector)) AS rank_v
            FROM handbook_chunks
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :cand_k
        ),
        fts_search AS (
            SELECT
                id,
                page_number,
                section_hint,
                content,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', :qtext)) DESC
                ) AS rank_f
            FROM handbook_chunks
            WHERE to_tsvector('english', content) @@ plainto_tsquery('english', :qtext)
            LIMIT :cand_k
        ),
        combined AS (
            SELECT
                COALESCE(v.id, f.id) AS id,
                COALESCE(v.page_number, f.page_number) AS page_number,
                COALESCE(v.section_hint, f.section_hint) AS section_hint,
                COALESCE(v.content, f.content) AS content,
                (COALESCE(1.0 / (:rrf_k + v.rank_v), 0.0) + COALESCE(1.0 / (:rrf_k + f.rank_f), 0.0)) AS rrf_score
            FROM vector_search v
            FULL OUTER JOIN fts_search f ON v.id = f.id
        )
        SELECT id, page_number, section_hint, content, rrf_score
        FROM combined
        ORDER BY rrf_score DESC
        LIMIT :cand_k
    """)

    rows = (
        await db.execute(
            sql,
            {"qvec": q_vec_str, "qtext": query, "cand_k": candidate_k, "rrf_k": rrf_k},
        )
    ).mappings().all()

    candidates = [dict(r) for r in rows]
    if not candidates:
        return []

    reranker = get_reranker()
    pairs = [(query, c["content"]) for c in candidates]
    scores = reranker.predict(pairs)

    for c, s in zip(candidates, scores):
        c["rrf_score"] = round(float(c["rrf_score"]), 5)
        c["rerank_score"] = round(float(s), 4)

    candidates = apply_level_penalty(candidates, target_level)
    return candidates[:top_k]


async def retrieve_multi_query(
    db: AsyncSession,
    submission_text: str,
    institution_type: str = "Engineering and Technology",
    location_category: str = "Urban",
    per_query_k: int = 2,
    max_total_chunks: int = 8,
    candidate_k: int = 12,
    rrf_k: int = 60,
) -> List[Dict]:
    """Decompose submission into level-scoped facets, fetch candidates, and run ONE batched Cross-Encoder pass."""
    target_level = detect_programme_level(submission_text, institution_type)
    facet_queries = build_scoped_facet_queries(submission_text, institution_type, location_category)

    embed_model = get_embed_model()
    # Batch-encode all facet queries in one call instead of looping
    q_vecs = embed_model.encode(facet_queries, normalize_embeddings=True).tolist()

    sql = text("""
        WITH vector_search AS (
            SELECT
                id,
                page_number,
                section_hint,
                content,
                ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:qvec AS vector)) AS rank_v
            FROM handbook_chunks
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :cand_k
        ),
        fts_search AS (
            SELECT
                id,
                page_number,
                section_hint,
                content,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', :qtext)) DESC
                ) AS rank_f
            FROM handbook_chunks
            WHERE to_tsvector('english', content) @@ plainto_tsquery('english', :qtext)
            LIMIT :cand_k
        ),
        combined AS (
            SELECT
                COALESCE(v.id, f.id) AS id,
                COALESCE(v.page_number, f.page_number) AS page_number,
                COALESCE(v.section_hint, f.section_hint) AS section_hint,
                COALESCE(v.content, f.content) AS content,
                (COALESCE(1.0 / (:rrf_k + v.rank_v), 0.0) + COALESCE(1.0 / (:rrf_k + f.rank_f), 0.0)) AS rrf_score
            FROM vector_search v
            FULL OUTER JOIN fts_search f ON v.id = f.id
        )
        SELECT id, page_number, section_hint, content, rrf_score
        FROM combined
        ORDER BY rrf_score DESC
        LIMIT :cand_k
    """)

    # Gather candidate chunks per facet and keep best query for reranking
    seen_ids = {}
    pairs = []
    pair_meta = []

    for q, q_vec in zip(facet_queries, q_vecs):
        q_vec_str = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
        rows = (
            await db.execute(
                sql,
                {"qvec": q_vec_str, "qtext": q, "cand_k": candidate_k, "rrf_k": rrf_k},
            )
        ).mappings().all()

        for r in rows:
            item = dict(r)
            item["rrf_score"] = round(float(item["rrf_score"]), 5)
            cid = item["id"]
            if cid not in seen_ids or item["rrf_score"] > seen_ids[cid]["rrf_score"]:
                seen_ids[cid] = item
                pairs.append((q, item["content"]))
                pair_meta.append(item)

    if not pair_meta:
        return []

    # Single batched Cross-Encoder prediction call (much faster on CPU)
    reranker = get_reranker()
    scores = reranker.predict(pairs, batch_size=32)

    best_by_id: Dict[int, Dict] = {}
    for item, s in zip(pair_meta, scores):
        item_copy = dict(item)
        item_copy["rerank_score"] = round(float(s), 4)
        cid = item_copy["id"]
        if cid not in best_by_id or item_copy["rerank_score"] > best_by_id[cid]["rerank_score"]:
            best_by_id[cid] = item_copy

    merged = apply_level_penalty(list(best_by_id.values()), target_level)
    return merged[:max_total_chunks]