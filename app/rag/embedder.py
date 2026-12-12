from functools import lru_cache
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedder()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    model = get_embedder()
    # BGE models use a retrieval instruction prefix for queries
    prefixed = f"Represent this sentence for searching relevant passages: {query}"
    vector = model.encode([prefixed], normalize_embeddings=True, show_progress_bar=False)[0]
    return vector.tolist()
