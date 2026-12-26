"""Valkey / Redis cache wrapper with graceful degradation.

Caches query embeddings and retrieval results. Any cache error (timeout,
connection refused, failover) is logged and treated as a cache miss so the
retrieval path keeps working directly against PostgreSQL.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class Cache:
    def __init__(self, url: str = "", ttl_seconds: int = 3600, timeout_seconds: float = 0.5):
        self._url = url
        self._ttl = ttl_seconds
        self._client = None
        self.enabled = bool(url)
        if self.enabled:
            try:
                from redis.asyncio import Redis

                self._client = Redis.from_url(
                    url,
                    decode_responses=True,
                    socket_timeout=timeout_seconds,
                    socket_connect_timeout=timeout_seconds,
                    health_check_interval=30,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("cache disabled: %s", exc)
                self.enabled = False

    @staticmethod
    def key(namespace: str, payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"dentai:rag:{namespace}:{digest}"

    async def get_json(self, key: str) -> Any | None:
        if not self.enabled or self._client is None:
            return None
        try:
            value = await self._client.get(key)
            return json.loads(value) if value else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache get failed (%s); bypassing cache", exc.__class__.__name__)
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        if not self.enabled or self._client is None:
            return
        try:
            await self._client.set(
                key, json.dumps(value, ensure_ascii=False, default=str), ex=ttl_seconds or self._ttl
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache set failed (%s); continuing", exc.__class__.__name__)

    async def bump_index_version(self) -> None:
        """Invalidate retrieval results after ingestion by bumping a version key."""
        if not self.enabled or self._client is None:
            return
        try:
            await self._client.incr("dentai:rag:index_version")
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache version bump failed (%s)", exc.__class__.__name__)

    async def index_version(self) -> int:
        if not self.enabled or self._client is None:
            return 0
        try:
            value = await self._client.get("dentai:rag:index_version")
            return int(value) if value else 0
        except Exception:  # noqa: BLE001
            return 0

    async def ping(self) -> bool:
        if not self.enabled or self._client is None:
            return False
        try:
            return bool(await self._client.ping())
        except Exception:  # noqa: BLE001
            return False

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:  # noqa: BLE001
                pass
