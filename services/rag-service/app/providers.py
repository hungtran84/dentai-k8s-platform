"""Pluggable embedding and reranker clients.

Embedding providers: AWS Bedrock (bedrock-runtime), Hugging Face TEI / vLLM (HTTP),
and Ollama (local development).
Reranker providers: AWS Bedrock (Cohere Rerank), Hugging Face TEI (HTTP), or none.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Literal, Protocol, Sequence

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

InputType = Literal["query", "document"]


class ProviderError(RuntimeError):
    """Raised when an upstream model provider fails."""


class EmbeddingProvider(Protocol):
    name: str

    async def embed(self, texts: Sequence[str], input_type: InputType = "document") -> list[list[float]]: ...

    async def close(self) -> None: ...


class Reranker(Protocol):
    name: str

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[tuple[int, float]]: ...

    async def close(self) -> None: ...


def _check_dim(vectors: list[list[float]], expected: int) -> list[list[float]]:
    for vec in vectors:
        if len(vec) != expected:
            raise ProviderError(
                f"embedding dimension mismatch: got {len(vec)}, expected {expected} "
                "(EMBEDDING_DIM must match the vector(N) column)"
            )
    return vectors


# --- Embeddings -------------------------------------------------------------
class TEIEmbedding:
    """Hugging Face Text Embeddings Inference (also works with TEI-compatible servers)."""

    name = "tei"

    def __init__(
        self,
        base_url: str,
        dim: int,
        timeout: float = 30.0,
        batch_size: int = 16,
        model: str = "",
        query_prefix: str = "",
        document_prefix: str = "",
    ):
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)
        self._dim = dim
        self._batch = max(1, batch_size)
        self._model = model
        self._prefixes = {"query": query_prefix, "document": document_prefix}
        # Retry transient connection failures, e.g. while the embedding pod is
        # restarted or moved to another node, so ingestion does not drop documents.
        self._retries = 6
        self._retry_backoff = 5.0
        # None = unknown; True = native TEI POST /embed; False = OpenAI-compatible POST /embeddings
        # (used by TEI-compatible servers such as Infinity, whose CPU image is multi-arch).
        self._native_tei: bool | None = None

    async def _post(self, path: str, payload: dict[str, Any]) -> httpx.Response:
        attempt = 0
        while True:
            try:
                resp = await self._client.post(path, json=payload)
                if resp.status_code in (502, 503, 504) and attempt < self._retries:
                    raise httpx.RemoteProtocolError(f"embedding server returned {resp.status_code}")
                return resp
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                if attempt >= self._retries:
                    raise
                attempt += 1
                delay = self._retry_backoff * attempt
                logger.warning(
                    "embedding request %s failed (%s), retry %d/%d in %.0fs",
                    path, exc.__class__.__name__, attempt, self._retries, delay,
                )
                await asyncio.sleep(delay)

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        if self._native_tei is not False:
            resp = await self._post("/embed", {"inputs": batch, "truncate": True})
            if resp.status_code != 404:
                resp.raise_for_status()
                self._native_tei = True
                return resp.json()
            self._native_tei = False
        body: dict[str, Any] = {"input": batch}
        if self._model:
            body["model"] = self._model
        resp = await self._post("/embeddings", body)
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda item: int(item.get("index", 0)))
        return [item["embedding"] for item in data]

    async def embed(self, texts: Sequence[str], input_type: InputType = "document") -> list[list[float]]:
        prefix = self._prefixes.get(input_type, "")
        prepared = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
        out: list[list[float]] = []
        try:
            for i in range(0, len(prepared), self._batch):
                out.extend(await self._embed_batch(prepared[i : i + self._batch]))
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise ProviderError(f"TEI embedding failed: {exc.__class__.__name__}") from exc
        return _check_dim(out, self._dim)

    async def close(self) -> None:
        await self._client.aclose()


class OllamaEmbedding:
    """Ollama local embeddings (POST /api/embed), handy for MacBook development."""

    name = "ollama"

    def __init__(self, base_url: str, model: str, dim: int, timeout: float = 60.0):
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)
        self._model = model
        self._dim = dim

    async def embed(self, texts: Sequence[str], input_type: InputType = "document") -> list[list[float]]:
        try:
            resp = await self._client.post("/api/embed", json={"model": self._model, "input": list(texts)})
            resp.raise_for_status()
            vectors = resp.json()["embeddings"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise ProviderError(f"Ollama embedding failed: {exc.__class__.__name__}") from exc
        return _check_dim(vectors, self._dim)

    async def close(self) -> None:
        await self._client.aclose()


class BedrockEmbedding:
    """Amazon Bedrock embeddings via bedrock-runtime (Titan Text Embeddings V2 or Cohere Embed)."""

    name = "bedrock"

    def __init__(self, region: str, model_id: str, dim: int):
        import boto3

        self._client = boto3.client("bedrock-runtime", region_name=region)
        self._model_id = model_id
        self._dim = dim

    def _invoke(self, body: dict[str, Any]) -> dict[str, Any]:
        resp = self._client.invoke_model(
            modelId=self._model_id,
            body=json.dumps(body),
            accept="application/json",
            contentType="application/json",
        )
        return json.loads(resp["body"].read())

    def _embed_sync(self, texts: Sequence[str], input_type: InputType) -> list[list[float]]:
        if self._model_id.startswith("cohere."):
            data = self._invoke(
                {
                    "texts": list(texts),
                    "input_type": "search_query" if input_type == "query" else "search_document",
                    "truncate": "END",
                }
            )
            embeddings = data["embeddings"]
            if isinstance(embeddings, dict):  # newer Cohere responses keyed by type
                embeddings = embeddings.get("float", [])
            return embeddings
        # Titan embeddings accept a single inputText per call.
        vectors = []
        for text in texts:
            body: dict[str, Any] = {"inputText": text}
            if "v2" in self._model_id:
                body.update({"dimensions": self._dim, "normalize": True})
            vectors.append(self._invoke(body)["embedding"])
        return vectors

    async def embed(self, texts: Sequence[str], input_type: InputType = "document") -> list[list[float]]:
        try:
            vectors = await asyncio.to_thread(self._embed_sync, texts, input_type)
        except Exception as exc:  # noqa: BLE001 - botocore raises many error types
            raise ProviderError(f"Bedrock embedding failed: {exc.__class__.__name__}") from exc
        return _check_dim(vectors, self._dim)

    async def close(self) -> None:
        return None


# --- Rerankers --------------------------------------------------------------
class NoopReranker:
    name = "none"

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        return [(i, 0.0) for i in range(min(top_n, len(documents)))]

    async def close(self) -> None:
        return None


class TEIReranker:
    name = "tei"

    def __init__(self, base_url: str, timeout: float = 30.0):
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        try:
            resp = await self._client.post(
                "/rerank",
                json={"query": query, "texts": list(documents), "truncate": True, "raw_scores": False},
            )
            resp.raise_for_status()
            results = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"TEI rerank failed: {exc.__class__.__name__}") from exc
        ranked = sorted(results, key=lambda r: r["score"], reverse=True)
        return [(int(r["index"]), float(r["score"])) for r in ranked[:top_n]]

    async def close(self) -> None:
        await self._client.aclose()


class BedrockReranker:
    """Cohere Rerank on Amazon Bedrock (bedrock-runtime InvokeModel)."""

    name = "bedrock"

    def __init__(self, region: str, model_id: str):
        import boto3

        self._client = boto3.client("bedrock-runtime", region_name=region)
        self._model_id = model_id

    def _rerank_sync(self, query: str, documents: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        resp = self._client.invoke_model(
            modelId=self._model_id,
            body=json.dumps(
                {
                    "query": query,
                    "documents": list(documents),
                    "top_n": top_n,
                    "api_version": 2,
                }
            ),
            accept="application/json",
            contentType="application/json",
        )
        data = json.loads(resp["body"].read())
        return [(int(r["index"]), float(r["relevance_score"])) for r in data["results"]]

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        try:
            return await asyncio.to_thread(self._rerank_sync, query, documents, top_n)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Bedrock rerank failed: {exc.__class__.__name__}") from exc

    async def close(self) -> None:
        return None


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "bedrock":
        return BedrockEmbedding(
            settings.aws_region, settings.bedrock_embedding_model_id, settings.embedding_dim
        )
    if settings.embedding_provider == "ollama":
        return OllamaEmbedding(
            settings.embedding_base_url,
            settings.ollama_model,
            settings.embedding_dim,
            settings.embedding_timeout_seconds,
        )
    return TEIEmbedding(
        settings.embedding_base_url,
        settings.embedding_dim,
        settings.embedding_timeout_seconds,
        settings.embedding_batch_size,
        model=settings.embedding_model,
        query_prefix=settings.embedding_query_prefix,
        document_prefix=settings.embedding_document_prefix,
    )


def build_reranker(settings: Settings) -> Reranker:
    if settings.rerank_provider == "bedrock":
        return BedrockReranker(settings.aws_region, settings.bedrock_rerank_model_id)
    if settings.rerank_provider == "tei":
        return TEIReranker(settings.rerank_base_url, settings.rerank_timeout_seconds)
    return NoopReranker()
