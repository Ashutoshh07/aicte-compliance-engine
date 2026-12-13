import asyncio
import time
import statistics
from app.db.session import AsyncSessionLocal
from app.rag.retriever import hybrid_search

BENCHMARK_QUERIES = [
    {"query": "minimum administrative area ADA for intake up to 300", "expected_keyword": "750"},
    {"query": "access and circulation area ACA percentage of built-up area", "expected_keyword": "25%"},
    {"query": "land requirement FSI FAR norms for technical institutions", "expected_keyword": "FSI"},
    {"query": "sharing of laboratories in allied branches engineering", "expected_keyword": "50%"},
    {"query": "faculty student ratio for under graduate engineering degree", "expected_keyword": "1:20"},
    {"query": "extension of approval EoA existing technical institution", "expected_keyword": "Extension of Approval"},
    {"query": "barrier free environment ramp lift for differently abled", "expected_keyword": "Barrier"},
    {"query": "anti ragging committee affidavit compliance norms", "expected_keyword": "Ragging"},
]


async def main():
    hits = 0
    reciprocal_ranks = []
    latencies = []

    async with AsyncSessionLocal() as db:
        for item in BENCHMARK_QUERIES:
            t0 = time.perf_counter()
            results = await hybrid_search(db, query=item["query"], top_k=5)
            latencies.append((time.perf_counter() - t0) * 1000)

            rank_found = 0
            for idx, r in enumerate(results, start=1):
                if item["expected_keyword"].lower() in r["content"].lower():
                    rank_found = idx
                    break

            if rank_found > 0:
                hits += 1
                reciprocal_ranks.append(1.0 / rank_found)
            else:
                reciprocal_ranks.append(0.0)

            print(f"[Rank {rank_found or 'MISS'}] {item['query']}")

    n = len(BENCHMARK_QUERIES)
    print("\n--- RAG Retrieval Evaluation Summary ---")
    print(f"Hit Rate@5 (Recall@5): {(hits / n) * 100:.1f}% ({hits}/{n})")
    print(f"MRR@5:                 {sum(reciprocal_ranks) / n:.3f}")
    print(f"Median Latency (p50):  {statistics.median(latencies):.1f} ms")


if __name__ == "__main__":
    asyncio.run(main())
