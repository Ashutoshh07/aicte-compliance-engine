from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from app.rag.embedder import embed_query


async def hybrid_search(db: AsyncSession, query: str, top_k: int = 5) -> list[dict]:
    query_vec = embed_query(query)
    vec_str = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"

    sql = text("""
        WITH semantic AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:qvec AS vector)) AS rank
            FROM handbook_chunks
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT 20
        ),
        keyword AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_vector, plainto_tsquery('english', :qtext)) DESC) AS rank
            FROM handbook_chunks
            WHERE search_vector @@ plainto_tsquery('english', :qtext)
            ORDER BY ts_rank_cd(search_vector, plainto_tsquery('english', :qtext)) DESC
            LIMIT 20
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
        LIMIT :top_k;
    """)

    result = await db.execute(sql, {"qvec": vec_str, "qtext": query, "top_k": top_k})
    rows = result.fetchall()
    return [
        {
            "id": row.id,
            "page_number": row.page_number,
            "section_hint": row.section_hint,
            "content": row.content,
            "rrf_score": round(float(row.rrf_score), 5),
        }
        for row in rows
    ]
