import hashlib
import json
import redis.asyncio as redis
from app.core.config import settings

redis_client = redis.from_url(settings.redis_url, decode_responses=True)
CACHE_TTL_SECONDS = 86400


def make_cache_key(prefix: str, payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


async def get_cached_json(key: str) -> dict | None:
    raw = await redis_client.get(key)
    if not raw:
        return None
    return json.loads(raw)


async def set_cached_json(key: str, value: dict, ttl: int = CACHE_TTL_SECONDS) -> None:
    await redis_client.setex(key, ttl, json.dumps(value))
