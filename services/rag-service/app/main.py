"""DentAI RAG service — Layer 3 knowledge & retrieval API.

Endpoints:
- GET  /healthz      liveness
- GET  /readyz       readiness (PostgreSQL reachable; cache reported but not required)
- POST /v1/retrieve  hybrid retrieval (vector + full-text, RRF, rerank) for any LLM
- POST /v1/ingest    trigger incremental (or full) ingestion
- GET  /v1/stats     document / chunk counts
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from app import __version__
from app.cache import Cache
from app.config import Settings, get_settings
from app.db import Database
from app.ingest import Ingestor, build_connectors
from app.providers import (
    EmbeddingProvider,
    ProviderError,
    Reranker,
    build_embedding_provider,
    build_reranker,
)

logger = logging.getLogger(__name__)


# --- Schemas ----------------------------------------------------------------
class RetrievalFilters(BaseModel):
    product: str | None = Field(default=None, max_length=128)
    lang: str | None = Field(default=None, max_length=16)
    doc_type: str | None = Field(default=None, max_length=64)

    def as_metadata(self) -> dict[str, str]:
        return {k: v for k, v in self.model_dump().items() if v}


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    filters: RetrievalFilters | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    rerank: bool = True


class RetrievedChunk(BaseModel):
    doc_id: str
    chunk_id: int
    title: str
    heading_path: str = ""
    content: str
    score: float
    rrf_score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    citation_url: str | None = None


class RetrieveResponse(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    candidates: int
    reranked: bool
    cache_hit: bool = False
    took_ms: float


class IngestRequest(BaseModel):
    sources: list[str] | None = Field(
        default=None, description="Subset of configured sources: local, help_center"
    )
    full: bool = Field(default=False, description="Ignore sync cursor and rescan every document")
    wait: bool = Field(default=True, description="Wait for completion; false runs in background")


# --- Retrieval core ---------------------------------------------------------
class Retriever:
    def __init__(
        self,
        db: Database,
        cache: Cache,
        embedder: EmbeddingProvider,
        reranker: Reranker,
        settings: Settings,
    ):
        self.db = db
        self.cache = cache
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings

    async def _embed_query(self, query: str) -> list[float]:
        key = self.cache.key(
            "qemb",
            {"q": query, "p": self.embedder.name, "m": self.settings.embedding_model},
        )
        cached = await self.cache.get_json(key)
        if cached:
            return cached
        vector = (await self.embedder.embed([query], input_type="query"))[0]
        await self.cache.set_json(key, vector, self.settings.embedding_cache_ttl_seconds)
        return vector

    async def retrieve(self, req: RetrieveRequest) -> RetrieveResponse:
        started = time.perf_counter()
        s = self.settings
        top_k = req.top_k or s.default_top_k
        min_score = s.default_min_score if req.min_score is None else req.min_score
        filters = req.filters.as_metadata() if req.filters else {}
        use_rerank = req.rerank and self.reranker.name != "none"

        version = await self.cache.index_version()
        result_key = self.cache.key(
            "retrieve",
            {
                "q": req.query.strip().lower(),
                "f": filters,
                "k": top_k,
                "min": min_score,
                "rr": use_rerank,
                "v": version,
            },
        )
        cached = await self.cache.get_json(result_key)
        if cached:
            cached["cache_hit"] = True
            cached["took_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return RetrieveResponse(**cached)

        query_vec = await self._embed_query(req.query)
        rows = await self.db.hybrid_search(
            query_vec,
            req.query,
            filters=filters,
            candidates=max(s.retrieval_candidates, top_k),
            rrf_k=s.rrf_k,
        )

        reranked = False
        scored: list[tuple[dict[str, Any], float]]
        if use_rerank and rows:
            try:
                order = await self.reranker.rerank(
                    req.query, [r["content"] for r in rows], top_n=len(rows)
                )
                scored = [(rows[i], score) for i, score in order if 0 <= i < len(rows)]
                reranked = True
            except ProviderError as exc:
                logger.warning("reranker unavailable, falling back to RRF order: %s", exc)
                scored = [(r, r["cosine_similarity"]) for r in rows]
        else:
            scored = [(r, r["cosine_similarity"]) for r in rows]

        chunks = [
            RetrievedChunk(
                doc_id=row["doc_id"],
                chunk_id=int(row["id"]),
                title=row["title"],
                heading_path=row.get("heading_path") or "",
                content=row["content"],
                score=round(float(score), 6),
                rrf_score=round(float(row["rrf_score"]), 6),
                metadata=row.get("metadata") or {},
                citation_url=row.get("citation_url"),
            )
            for row, score in scored
            if float(score) >= min_score
        ][:top_k]

        resp = RetrieveResponse(
            query=req.query,
            chunks=chunks,
            candidates=len(rows),
            reranked=reranked,
            took_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        await self.cache.set_json(result_key, resp.model_dump(), s.cache_ttl_seconds)
        return resp


# --- App --------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    db = Database(
        settings.database_url,
        settings.db_pool_min_size,
        settings.db_pool_max_size,
        settings.db_connect_timeout_seconds,
    )
    await db.open()
    cache = Cache(settings.valkey_url, settings.cache_ttl_seconds, settings.cache_timeout_seconds)
    embedder = build_embedding_provider(settings)
    reranker = build_reranker(settings)

    app.state.settings = settings
    app.state.db = db
    app.state.cache = cache
    app.state.embedder = embedder
    app.state.reranker = reranker
    app.state.retriever = Retriever(db, cache, embedder, reranker, settings)
    app.state.ingestor = Ingestor(db, embedder, settings, cache)
    app.state.background_tasks = set()

    if settings.ingest_on_startup:
        async def _bootstrap() -> None:
            try:
                await app.state.ingestor.run(build_connectors(settings))
            except Exception:  # noqa: BLE001
                logger.exception("startup ingestion failed")

        task = asyncio.create_task(_bootstrap())
        app.state.background_tasks.add(task)
        task.add_done_callback(app.state.background_tasks.discard)

    yield

    await embedder.close()
    await reranker.close()
    await cache.close()
    await db.close()


app = FastAPI(
    title="DentAI RAG Service",
    version=__version__,
    description="Layer 3 knowledge & retrieval subsystem serving cited chunks to any LLM.",
    lifespan=lifespan,
)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(response: Response) -> dict[str, Any]:
    db_ok = await app.state.db.ping()
    cache_ok = await app.state.cache.ping()
    if not db_ok:
        response.status_code = 503
    return {
        "status": "ready" if db_ok else "not_ready",
        "database": db_ok,
        "cache": cache_ok if app.state.cache.enabled else "disabled",
    }


@app.post("/v1/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    try:
        return await app.state.retriever.retrieve(req)
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/v1/ingest")
async def ingest(req: IngestRequest | None = None) -> dict[str, Any]:
    req = req or IngestRequest()
    ingestor: Ingestor = app.state.ingestor
    if ingestor.running:
        raise HTTPException(status_code=409, detail="ingestion already running")
    try:
        connectors = build_connectors(app.state.settings, req.sources)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if req.wait:
        try:
            report = await ingestor.run(connectors, full=req.full)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": "completed", **report}

    async def _run() -> None:
        try:
            await ingestor.run(connectors, full=req.full)
        except Exception:  # noqa: BLE001
            logger.exception("background ingestion failed")

    task = asyncio.create_task(_run())
    app.state.background_tasks.add(task)
    task.add_done_callback(app.state.background_tasks.discard)
    return {"status": "started", "sources": [c.source for c in connectors]}


@app.get("/v1/stats")
async def stats() -> dict[str, Any]:
    try:
        return await app.state.db.stats()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail="database unavailable") from exc
