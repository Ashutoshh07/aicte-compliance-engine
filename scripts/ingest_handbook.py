import asyncio
import re
import fitz  # PyMuPDF
from sqlalchemy import text
from app.db.session import engine, AsyncSessionLocal
from app.db.models import Base, HandbookChunk
from app.rag.embedder import embed_texts

PDF_PATH = "data/aicte_handbook_2024_2027.pdf"
TARGET_WORDS = 190
OVERLAP_SENTENCES = 1


def clean_pdf_text(raw: str) -> str:
    # Fix hyphenated line-wraps like "Ame-\nnities" -> "Amenities"
    txt = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", raw)
    # Remove running headers/footers like "Approval Process Handbook 2024-2027 86"
    txt = re.sub(r"Approval Process Handbook\s+2024[-–]2027\s*\d*", " ", txt, flags=re.IGNORECASE)
    # Collapse newlines and extra spaces
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def extract_section_title(text_block: str, fallback: str) -> str:
    match = re.search(
        r"((?:Chapter|Annexure)[-\s]*\d+[A-Za-z0-9.\s-]{0,45}|\b\d+\.\d+(?:\.\d+)?\s+[A-Z][A-Za-z0-9/(),\s-]{4,55})",
        text_block,
    )
    if match:
        title = re.sub(r"\s+", " ", match.group(1)).strip(" .-")
        return title[:75]
    return fallback


def split_into_clean_clauses(cleaned_text: str) -> list[str]:
    # Split before major numbered clauses (e.g., " 3.3 ", " 6.18 ") or sentence boundaries
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|(?=\b\d+\.\d+\s+[A-Z])", cleaned_text)
    chunks = []
    current: list[str] = []
    current_words = 0

    for part in parts:
        part = part.strip()
        if not part:
            continue
        words = len(part.split())
        if current and current_words + words > TARGET_WORDS:
            chunks.append(" ".join(current))
            current = current[-OVERLAP_SENTENCES:] if OVERLAP_SENTENCES else []
            current_words = sum(len(s.split()) for s in current)
        current.append(part)
        current_words += words

    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c.split()) >= 20]


async def ingest():
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text("TRUNCATE TABLE handbook_chunks RESTART IDENTITY"))

    doc = fitz.open(PDF_PATH)
    records = []
    last_section = "AICTE General Provision"

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        cleaned = clean_pdf_text(doc[page_idx].get_text("text"))
        if len(cleaned) < 80:
            continue
        for chunk_text in split_into_clean_clauses(cleaned):
            sec = extract_section_title(chunk_text, last_section)
            last_section = sec
            records.append((page_num, sec, chunk_text))

    print(f"Extracted {len(records)} clean, sentence-aligned clauses from {len(doc)} pages. Generating embeddings...")

    batch_size = 64
    async with AsyncSessionLocal() as db:
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            vectors = embed_texts([r[2] for r in batch])
            for (page_num, sec, content), vec in zip(batch, vectors):
                db.add(HandbookChunk(
                    page_number=page_num,
                    section_hint=sec,
                    content=content,
                    embedding=vec,
                ))
            await db.commit()
            print(f"Inserted {min(i + batch_size, len(records))}/{len(records)} chunks...")

        await db.execute(text("""
            UPDATE handbook_chunks
            SET search_vector = to_tsvector('english', coalesce(section_hint, '') || ' ' || content)
        """))
        await db.commit()

    print("Re-indexing complete! Every chunk now starts cleanly at a clause/sentence boundary.")


if __name__ == "__main__":
    asyncio.run(ingest())
