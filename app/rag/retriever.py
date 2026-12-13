from functools import lru_cache
from sentence_transformers import CrossEncoder
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from app.rag.embedder import embed_query

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL)


async def hybrid_search(db: AsyncSession, query: str, top_k: int = 5) -> list[dict]:
    query_vec = embed_query(query)
    vec_str = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"

    sql = text("""
        WITH semantic AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:qvec AS vector)) AS rank
            FROM handbook_chunks
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT 25
        ),
        keyword AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_vector, plainto_tsquery('english', :qtext)) DESC) AS rank
            FROM handbook_chunks
            WHERE search_vector @@ plainto_tsquery('english', :qtext)
            ORDER BY ts_rank_cd(search_vector, plainto_tsquery('english', :qtext)) DESC
            LIMIT 25
        ),
        rrf AS (
            SELECT
                COALESCE(s.id, k.id) AS id,
                COALESCE(1.0 / (60 + s.rank), 0.0) + COALESCE(1.0 / (60 + k.rank), 0.0) AS rrf_score
            FROM semantic s
            FULL OUTER JOIN keyword k ON s.id = k.id
        )
        SELECT c.id, c.page_number, c.section_hint, c.content, r.rrf_score
        FROM rrf r
        JOIN handbook_chunks c ON c.id = r.id
        ORDER BY r.rrf_score DESC
        LIMIT 15;
    """)

    result = await db.execute(sql, {"qvec": vec_str, "qtext": query})
    candidates = [
        {
            "id": row.id,
            "page_number": row.page_number,
            "section_hint": row.section_hint,
            "content": row.content,
            "rrf_score": round(float(row.rrf_score), 5),
        }
        for row in result.fetchall()
    ]

    if not candidates:
        return []

    reranker = get_reranker()
    pairs = [(query, c["content"]) for c in candidates]
    scores = reranker.predict(pairs)

    for c, score in zip(candidates, scores):
        c["rerank_score"] = round(float(score), 4)

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_k]
