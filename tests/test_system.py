import os
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.ml.gatekeeper import classify_submission


def test_ml_gatekeeper_routing():
    label_valid, conf_valid = classify_submission(
        "New UG engineering college with 2.0 acres land, 3200 sqm built-up area, 240 intake, 12 faculty"
    )
    assert label_valid == "valid_compliance"
    assert conf_valid > 0.5

    label_spam, _ = classify_submission("Tell me a joke about software engineers and coffee")
    assert label_spam == "off_topic"


@pytest.mark.asyncio
async def test_health_and_hybrid_retrieval():
    api_key = os.getenv("API_ACCESS_KEY", "")
    headers = {"X-API-Key": api_key} if api_key else {}

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["pgvector"] == "0.8.7"

        search = await client.get(
            "/search",
            params={"q": "built-up area and FSI norms", "top_k": 3},
            headers=headers,
        )
        assert search.status_code == 200
        results = search.json()["results"]
        assert len(results) == 3
        assert any("FSI" in r["content"] or "Built-up" in r["content"] for r in results)