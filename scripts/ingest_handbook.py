import asyncio
import re
import fitz  # PyMuPDF
from sqlalchemy import text
from app.db.session import engine, AsyncSessionLocal
from app.db.models import Base, HandbookChunk
from app.rag.embedder import embed_texts

PDF_PATH = "/app/data/aicte_handbook_2024_2027.pdf"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


def extract_section_hint(text_block: str) -> str:
    for line in text_block.splitlines():
        clean = line.strip()
        if re.match(r"^(CHAPTER|Chapter|Annexure|Appendix|\d+\.\d+)", clean):
            return clean[:200]
    return "General Regulatory Provision"


def chunk_text(text_content: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text_content).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + size
        chunks.append(cleaned[start:end])
        start += size - overlap
    return chunks


async def run_ingestion():
    print("Creating tables & indexes if not present...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as session:
        existing = await session.execute(text("SELECT COUNT(*) FROM handbook_chunks"))
        if existing.scalar() > 0:
            print("Handbook already ingested. Skipping.")
            return

        doc = fitz.open(PDF_PATH)
        print(f"Opened {PDF_PATH} ({len(doc)} pages). Extracting & embedding chunks...")

        records = []
        for page_idx, page in enumerate(doc):
            raw_text = page.get_text("text")
            hint = extract_section_hint(raw_text)
            for chunk in chunk_text(raw_text):
                records.append((page_idx + 1, hint, chunk))

        batch_size = 64
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            embeddings = embed_texts([item[2] for item in batch])
            objs = [
                HandbookChunk(
                    page_number=item[0],
                    section_hint=item[1],
                    content=item[2],
                    embedding=emb,
                )
                for item, emb in zip(batch, embeddings)
            ]
            session.add_all(objs)
            await session.commit()
            print(f"Ingested {min(i + batch_size, len(records))}/{len(records)} chunks...")

        print("Ingestion complete!")


if __name__ == "__main__":
    asyncio.run(run_ingestion())
