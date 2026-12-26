"""PostgreSQL access: hybrid search (pgvector HNSW + tsvector, fused with RRF)
and transactional per-document upserts for incremental ingestion.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Sequence

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)


def vector_literal(values: Sequence[float]) -> str:
    """Format a float sequence as a pgvector literal: ``[0.1,0.2,...]``."""
    return "[" + ",".join(f"{float(v):.8g}" for v in values) + "]"


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[Any]], k: int = 60
) -> list[tuple[Any, float]]:
    """Fuse several ranked ID lists with Reciprocal Rank Fusion.

    score(d) = sum over rankings of 1 / (k + rank(d)), with 1-based ranks.
    Returns (id, score) pairs sorted by descending score; ties keep first appearance.
    """
    scores: dict[Any, float] = {}
    order: dict[Any, int] = {}
    position = 0
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            if item not in order:
                order[item] = position
                position += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))


def diff_documents(
    incoming: dict[str, str], existing: dict[str, str]
) -> tuple[list[str], list[str], list[str]]:
    """Hash-based incremental diff.

    Args:
        incoming: doc_id -> content_hash from the current source snapshot.
        existing: doc_id -> content_hash currently stored.

    Returns:
        (new, changed, unchanged) doc_id lists.
    """
    new: list[str] = []
    changed: list[str] = []
    unchanged: list[str] = []
    for doc_id, digest in incoming.items():
        if doc_id not in existing:
            new.append(doc_id)
        elif existing[doc_id] != digest:
            changed.append(doc_id)
        else:
            unchanged.append(doc_id)
    return new, changed, unchanged


@dataclass
class ChunkRecord:
    chunk_index: int
    content: str
    embedding: list[float]
    heading_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentRecord:
    doc_id: str
    source: str
    title: str
    content_hash: str
    source_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    source_updated_at: datetime | None = None
    chunks: list[ChunkRecord] = field(default_factory=list)


HYBRID_SEARCH_SQL = """
WITH params AS (
    SELECT %(query_vec)s::vector AS qvec,
           websearch_to_tsquery('simple', %(query_text)s) AS tsq
),
filtered AS (
    SELECT c.id, c.embedding, c.tsv
    FROM kb_chunks c
    WHERE c.metadata @> %(filters)s::jsonb
),
dense AS (
    SELECT f.id,
           ROW_NUMBER() OVER (ORDER BY f.embedding <=> p.qvec) AS rank
    FROM filtered f, params p
    ORDER BY f.embedding <=> p.qvec
    LIMIT %(candidates)s
),
sparse AS (
    SELECT f.id,
           ROW_NUMBER() OVER (ORDER BY ts_rank_cd(f.tsv, p.tsq) DESC) AS rank
    FROM filtered f, params p
    WHERE f.tsv @@ p.tsq
    ORDER BY ts_rank_cd(f.tsv, p.tsq) DESC
    LIMIT %(candidates)s
),
fused AS (
    SELECT id, SUM(1.0 / (%(rrf_k)s + rank)) AS rrf_score
    FROM (
        SELECT id, rank FROM dense
        UNION ALL
        SELECT id, rank FROM sparse
    ) ranked
    GROUP BY id
)
SELECT c.id,
       c.doc_id,
       c.chunk_index,
       c.title,
       c.heading_path,
       c.content,
       c.citation_url,
       c.metadata,
       fused.rrf_score,
       1 - (c.embedding <=> (SELECT qvec FROM params)) AS cosine_similarity
FROM fused
JOIN kb_chunks c ON c.id = fused.id
ORDER BY fused.rrf_score DESC, cosine_similarity DESC
LIMIT %(candidates)s
"""


class Database:
    def __init__(self, dsn: str, min_size: int = 1, max_size: int = 10, timeout: int = 10):
        self._pool = AsyncConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            timeout=timeout,
            kwargs={"row_factory": dict_row},
            open=False,
        )

    async def open(self) -> None:
        await self._pool.open(wait=False)

    async def close(self) -> None:
        await self._pool.close()

    async def ping(self) -> bool:
        try:
            async with self._pool.connection(timeout=3) as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception as exc:  # noqa: BLE001 - readiness must never raise
            logger.warning("database ping failed: %s", exc.__class__.__name__)
            return False

    async def apply_schema(self, sql_path: str) -> None:
        with open(sql_path, "r", encoding="utf-8") as fh:
            sql = fh.read()
        async with self._pool.connection() as conn:
            await conn.execute(sql)

    # --- Retrieval ---------------------------------------------------------
    async def hybrid_search(
        self,
        query_embedding: Sequence[float],
        query_text: str,
        filters: dict[str, Any] | None = None,
        candidates: int = 20,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        clean_filters = {k: v for k, v in (filters or {}).items() if v is not None}
        params = {
            "query_vec": vector_literal(query_embedding),
            "query_text": query_text,
            "filters": json.dumps(clean_filters),
            "candidates": candidates,
            "rrf_k": rrf_k,
        }
        async with self._pool.connection() as conn:
            cur = await conn.execute(HYBRID_SEARCH_SQL, params)
            rows = await cur.fetchall()
        for row in rows:
            row["rrf_score"] = float(row["rrf_score"])
            row["cosine_similarity"] = float(row["cosine_similarity"])
        return rows

    async def chunks_for_articles(
        self,
        doc_ids: Sequence[str],
        query_embedding: Sequence[float],
    ) -> list[dict[str, Any]]:
        """Return chunks of the given documents, closest to the query embedding first."""
        if not doc_ids:
            return []
        sql = """
        SELECT c.id, c.doc_id, c.chunk_index, c.title, c.heading_path, c.content,
               c.citation_url, c.metadata,
               1 - (c.embedding <=> %(query_vec)s::vector) AS cosine_similarity
        FROM kb_chunks c
        WHERE c.doc_id = ANY(%(doc_ids)s)
        ORDER BY c.embedding <=> %(query_vec)s::vector
        """
        params = {"query_vec": vector_literal(query_embedding), "doc_ids": list(doc_ids)}
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        for row in rows:
            row["cosine_similarity"] = float(row["cosine_similarity"])
            row.setdefault("rrf_score", 0.0)
        return rows

    # --- Ingestion ---------------------------------------------------------
    async def existing_hashes(self, source: str) -> dict[str, str]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT doc_id, content_hash FROM kb_documents WHERE source = %s",
                (source,),
            )
            rows = await cur.fetchall()
        return {r["doc_id"]: r["content_hash"] for r in rows}

    async def upsert_document(self, doc: DocumentRecord) -> str:
        """Insert or replace a document and its chunks atomically.

        Returns "unchanged", "created" or "updated". Chunks are only rewritten
        when the document content_hash changed.
        """
        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "SELECT content_hash FROM kb_documents WHERE doc_id = %s FOR UPDATE",
                    (doc.doc_id,),
                )
                row = await cur.fetchone()
                if row and row["content_hash"] == doc.content_hash:
                    return "unchanged"
                status = "updated" if row else "created"

                await conn.execute(
                    """
                    INSERT INTO kb_documents
                        (doc_id, source, title, source_url, content_hash, metadata,
                         source_updated_at, indexed_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (doc_id) DO UPDATE SET
                        source = EXCLUDED.source,
                        title = EXCLUDED.title,
                        source_url = EXCLUDED.source_url,
                        content_hash = EXCLUDED.content_hash,
                        metadata = EXCLUDED.metadata,
                        source_updated_at = EXCLUDED.source_updated_at,
                        indexed_at = NOW()
                    """,
                    (
                        doc.doc_id,
                        doc.source,
                        doc.title,
                        doc.source_url,
                        doc.content_hash,
                        Jsonb(doc.metadata),
                        doc.source_updated_at,
                    ),
                )
                await conn.execute("DELETE FROM kb_chunks WHERE doc_id = %s", (doc.doc_id,))
                if doc.chunks:
                    async with conn.cursor() as cur2:
                        await cur2.executemany(
                            """
                            INSERT INTO kb_chunks
                                (doc_id, chunk_index, title, heading_path, content,
                                 citation_url, metadata, embedding)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
                            """,
                            [
                                (
                                    doc.doc_id,
                                    ch.chunk_index,
                                    doc.title,
                                    ch.heading_path,
                                    ch.content,
                                    doc.source_url,
                                    Jsonb({**doc.metadata, **ch.metadata}),
                                    vector_literal(ch.embedding),
                                )
                                for ch in doc.chunks
                            ],
                        )
                return status

    async def delete_documents(self, doc_ids: Sequence[str]) -> int:
        if not doc_ids:
            return 0
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM kb_documents WHERE doc_id = ANY(%s)", (list(doc_ids),)
            )
            return cur.rowcount or 0

    async def get_sync_cursor(self, source: str) -> datetime | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT last_sync_at FROM kb_sync_state WHERE source = %s", (source,)
            )
            row = await cur.fetchone()
        return row["last_sync_at"] if row else None

    async def set_sync_cursor(
        self, source: str, last_sync_at: datetime | None, stats: dict[str, Any]
    ) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO kb_sync_state (source, last_sync_at, last_run_at, last_run_stats)
                VALUES (%s, %s, NOW(), %s)
                ON CONFLICT (source) DO UPDATE SET
                    last_sync_at = COALESCE(EXCLUDED.last_sync_at, kb_sync_state.last_sync_at),
                    last_run_at = NOW(),
                    last_run_stats = EXCLUDED.last_run_stats
                """,
                (source, last_sync_at, Jsonb(stats)),
            )

    async def stats(self) -> dict[str, int]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT (SELECT COUNT(*) FROM kb_documents) AS documents,"
                " (SELECT COUNT(*) FROM kb_chunks) AS chunks"
            )
            row = await cur.fetchone()
        return {"documents": int(row["documents"]), "chunks": int(row["chunks"])}
