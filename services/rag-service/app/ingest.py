"""Ingestion pipeline: connectors -> cleanup -> heading-aware chunking -> embeddings -> upsert.

Connectors:
- LocalDocsConnector: Markdown / text files (sample dental knowledge base).
- HelpCenterConnector: generic Zendesk-compatible Help Center REST JSON API.

Run as a CLI (Kubernetes CronJob):  python -m app.ingest [--full] [--source local]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Protocol

import httpx
import yaml

from app.config import Settings, get_settings
from app.db import ChunkRecord, Database, DocumentRecord, diff_documents
from app.providers import EmbeddingProvider, build_embedding_provider

logger = logging.getLogger(__name__)


# --- Documents --------------------------------------------------------------
@dataclass
class SourceDocument:
    doc_id: str
    source: str
    title: str
    content: str  # Markdown
    source_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    updated_at: datetime | None = None

    @property
    def content_hash(self) -> str:
        payload = json.dumps(
            {"title": self.title, "content": self.content, "metadata": self.metadata},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class FetchResult:
    documents: list[SourceDocument]
    seen_doc_ids: set[str] | None = None  # full snapshot ids, enables deletion detection
    max_updated_at: datetime | None = None


class Connector(Protocol):
    source: str

    async def fetch(self, since: datetime | None = None) -> FetchResult: ...


# --- Text helpers -----------------------------------------------------------
def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def html_to_markdown(html: str) -> str:
    """Convert Help Center HTML to Markdown, keeping headings, tables and lists."""
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup.find_all(["script", "style", "iframe", "noscript", "video"]):
        tag.decompose()
    md = markdownify(str(soup), heading_style="ATX", bullets="-")
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    if text.startswith("---"):
        parts = text.split("\n---", 1)
        if len(parts) == 2:
            meta = yaml.safe_load(parts[0][3:]) or {}
            body = parts[1].split("\n", 1)[1] if "\n" in parts[1] else ""
            if isinstance(meta, dict):
                return meta, body
    return {}, text


_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def estimate_tokens(text: str) -> int:
    """Cheap tokenizer-free estimate: words + punctuation, scaled for sub-word splits."""
    return int(len(_TOKEN_RE.findall(text)) * 1.3) or (1 if text.strip() else 0)


# --- Chunking ---------------------------------------------------------------
@dataclass
class Chunk:
    index: int
    content: str
    heading_path: str


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def _sections(markdown: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading_path, section_text) preserving heading hierarchy."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            sections.append((" > ".join(h for _, h in stack), text))
        buf.clear()

    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
            buf.append(line)
        else:
            buf.append(line)
    flush()
    return sections


def _split_long(text: str, max_tokens: int) -> list[str]:
    """Split an oversized block on paragraph, then sentence, then word boundaries."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        if estimate_tokens(para) <= max_tokens:
            pieces.append(para)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        current = ""
        for sent in sentences:
            candidate = f"{current} {sent}".strip()
            if current and estimate_tokens(candidate) > max_tokens:
                pieces.append(current)
                current = sent
            else:
                current = candidate
        if current:
            pieces.append(current)
    out: list[str] = []
    for piece in pieces:
        if estimate_tokens(piece) <= max_tokens:
            out.append(piece)
            continue
        words = piece.split()
        step = max(1, int(max_tokens / 1.3))
        out.extend(" ".join(words[i : i + step]) for i in range(0, len(words), step))
    return [p for p in out if p.strip()]


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    words = text.split()
    n = max(1, int(overlap_tokens / 1.3))
    return " ".join(words[-n:])


def chunk_markdown(
    markdown: str,
    target_tokens: int = 400,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
) -> list[Chunk]:
    """Heading-aware chunker.

    Packs paragraphs of the same section up to ~target_tokens (never above max_tokens),
    starts a new chunk at each heading boundary once the current chunk is reasonably
    filled, and carries ~overlap_tokens from the previous chunk within a section.
    """
    chunks: list[Chunk] = []

    for heading_path, section in _sections(markdown):
        blocks: list[str] = []
        for para in re.split(r"\n\s*\n", section):
            blocks.extend(_split_long(para.strip(), max_tokens) if para.strip() else [])

        current: list[str] = []
        current_tokens = 0
        overlap = ""

        def emit() -> None:
            nonlocal current, current_tokens, overlap
            if not current:
                return
            body = "\n\n".join(current).strip()
            if overlap and not body.startswith(overlap):
                body = f"{overlap}\n\n{body}"
            # Skip heading-only fragments.
            if body and not all(_HEADING_RE.match(l) for l in body.splitlines() if l.strip()):
                chunks.append(Chunk(len(chunks), body, heading_path))
                overlap = _tail_overlap(body, overlap_tokens)
            current = []
            current_tokens = 0

        for block in blocks:
            t = estimate_tokens(block)
            if current and current_tokens + t > target_tokens:
                emit()
            current.append(block)
            current_tokens += t
            if current_tokens >= max_tokens:
                emit()
        emit()

    return chunks


# --- Connectors -------------------------------------------------------------
class LocalDocsConnector:
    """Reads Markdown / text files from a directory. Optional YAML front matter supplies metadata."""

    source = "local"

    def __init__(self, root: str | Path):
        self._root = Path(root)

    async def fetch(self, since: datetime | None = None) -> FetchResult:
        docs: list[SourceDocument] = []
        seen: set[str] = set()
        if not self._root.is_dir():
            logger.warning("local docs path %s does not exist", self._root)
            return FetchResult(documents=[], seen_doc_ids=set())
        for path in sorted(self._root.rglob("*")):
            if path.suffix.lower() not in {".md", ".markdown", ".txt"} or not path.is_file():
                continue
            rel = path.relative_to(self._root).as_posix()
            meta, body = split_front_matter(path.read_text(encoding="utf-8"))
            doc_id = str(meta.get("doc_id") or f"local:{rel}")
            seen.add(doc_id)
            title = str(meta.get("title") or _first_heading(body) or path.stem)
            metadata = {
                "product": meta.get("product", "general"),
                "lang": meta.get("lang", "en"),
                "doc_type": meta.get("doc_type", "guide"),
                "path": rel,
            }
            if meta.get("version"):
                metadata["version"] = str(meta["version"])
            docs.append(
                SourceDocument(
                    doc_id=doc_id,
                    source=self.source,
                    title=title,
                    content=body.strip(),
                    source_url=meta.get("source_url") or f"kb://{rel}",
                    metadata=metadata,
                    updated_at=datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
                )
            )
        # Local directories are always a full snapshot, so removed files are pruned.
        return FetchResult(documents=docs, seen_doc_ids=seen)


def _first_heading(markdown: str) -> str | None:
    for line in markdown.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            return m.group(2).strip()
    return None


class HelpCenterConnector:
    """Generic Zendesk-compatible Help Center REST JSON API connector.

    Endpoints (public, no auth required for public Help Centers):
      GET /api/v2/help_center/{locale}/categories.json
      GET /api/v2/help_center/{locale}/sections.json
      GET /api/v2/help_center/{locale}/articles.json?per_page=100

    Incremental mode keeps only articles with updated_at > since. Full mode
    (since=None) returns the complete id snapshot so deleted articles are pruned.
    """

    def __init__(
        self,
        base_url: str,
        locale: str = "en-us",
        exclude_categories: set[str] | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ):
        self._base = base_url.rstrip("/")
        self._locale = locale
        self._exclude = {c.lower() for c in (exclude_categories or set())}
        self._client = client or httpx.AsyncClient(
            timeout=timeout, headers={"User-Agent": "dentai-rag-service/0.1"}
        )
        self.source = f"help_center:{locale}"

    async def _paginate(self, url: str, key: str) -> AsyncIterator[dict[str, Any]]:
        next_url: str | None = url
        while next_url:
            resp = await self._client.get(next_url)
            resp.raise_for_status()
            data = resp.json()
            for item in data.get(key, []):
                yield item
            next_url = data.get("next_page")

    async def fetch(self, since: datetime | None = None) -> FetchResult:
        api = f"{self._base}/api/v2/help_center/{self._locale}"
        categories = {
            c["id"]: c.get("name", "")
            async for c in self._paginate(f"{api}/categories.json?per_page=100", "categories")
        }
        sections = {
            s["id"]: s
            async for s in self._paginate(f"{api}/sections.json?per_page=100", "sections")
        }

        docs: list[SourceDocument] = []
        seen: set[str] = set()
        max_updated: datetime | None = since
        async for art in self._paginate(f"{api}/articles.json?per_page=100", "articles"):
            if art.get("draft"):
                continue
            section = sections.get(art.get("section_id"), {})
            category = categories.get(section.get("category_id"), "")
            if category.lower() in self._exclude:
                continue
            doc_id = f"hc:{self._locale}:{art['id']}"
            seen.add(doc_id)
            updated = parse_datetime(art.get("updated_at") or art.get("edited_at"))
            if updated and (max_updated is None or updated > max_updated):
                max_updated = updated
            if since and updated and updated <= since:
                continue
            body_md = html_to_markdown(art.get("body") or "")
            if len(body_md) < 40:  # video-only or empty articles add noise
                continue
            title = art.get("title") or art.get("name") or ""
            docs.append(
                SourceDocument(
                    doc_id=doc_id,
                    source=self.source,
                    title=title,
                    content=f"# {title}\n\n{body_md}",
                    source_url=art.get("html_url"),
                    metadata={
                        "article_id": art["id"],
                        "category": category,
                        "section": section.get("name", ""),
                        "product": _slug(category) or "general",
                        "lang": self._locale,
                        "doc_type": "help_center_article",
                        "labels": art.get("label_names", []),
                    },
                    updated_at=updated,
                )
            )
        return FetchResult(
            documents=docs,
            seen_doc_ids=None if since else seen,
            max_updated_at=max_updated,
        )

    async def close(self) -> None:
        await self._client.aclose()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def build_connectors(settings: Settings, sources: list[str] | None = None) -> list[Connector]:
    connectors: list[Connector] = []
    for name in sources or settings.ingest_source_list:
        if name == "local":
            connectors.append(LocalDocsConnector(settings.local_docs_path))
        elif name == "help_center":
            if not settings.help_center_base_url:
                raise ValueError("HELP_CENTER_BASE_URL is required for the help_center source")
            for locale in settings.help_center_locale_list:
                connectors.append(
                    HelpCenterConnector(
                        settings.help_center_base_url,
                        locale,
                        settings.help_center_excluded_categories,
                    )
                )
        else:
            raise ValueError(f"unknown ingestion source: {name}")
    return connectors


# --- Pipeline ---------------------------------------------------------------
class Ingestor:
    def __init__(self, db: Database, embedder: EmbeddingProvider, settings: Settings, cache: Any = None):
        self._db = db
        self._embedder = embedder
        self._settings = settings
        self._cache = cache
        self._lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self._lock.locked()

    async def run(self, connectors: list[Connector], full: bool = False) -> dict[str, Any]:
        if self._lock.locked():
            raise RuntimeError("ingestion already running")
        async with self._lock:
            report: dict[str, Any] = {"sources": {}}
            for connector in connectors:
                report["sources"][connector.source] = await self._run_source(connector, full)
            if self._cache is not None:
                await self._cache.bump_index_version()
            return report

    async def _run_source(self, connector: Connector, full: bool) -> dict[str, Any]:
        since = None if full else await self._db.get_sync_cursor(connector.source)
        fetched = await connector.fetch(since)
        existing = await self._db.existing_hashes(connector.source)
        incoming = {d.doc_id: d.content_hash for d in fetched.documents}
        new, changed, unchanged = diff_documents(incoming, existing)
        todo = set(new) | set(changed)

        stats = {
            "mode": "full" if since is None else "incremental",
            "fetched": len(fetched.documents),
            "created": 0,
            "updated": 0,
            "unchanged": len(unchanged),
            "deleted": 0,
            "chunks_written": 0,
            "failed": 0,
        }
        for doc in fetched.documents:
            if doc.doc_id not in todo:
                continue
            try:
                written, status = await self._index_document(doc)
                stats[status] = stats.get(status, 0) + 1
                stats["chunks_written"] += written
            except Exception as exc:  # noqa: BLE001 - keep going, report failures
                stats["failed"] += 1
                logger.exception("failed to index %s: %s", doc.doc_id, exc)

        if fetched.seen_doc_ids is not None:
            stale = [d for d in existing if d not in fetched.seen_doc_ids]
            stats["deleted"] = await self._db.delete_documents(stale)

        cursor = fetched.max_updated_at if stats["failed"] == 0 else None
        await self._db.set_sync_cursor(connector.source, cursor, stats)
        return stats

    async def _index_document(self, doc: SourceDocument) -> tuple[int, str]:
        chunks = chunk_markdown(
            doc.content,
            self._settings.chunk_target_tokens,
            self._settings.chunk_max_tokens,
            self._settings.chunk_overlap_tokens,
        )
        vectors = (
            await self._embedder.embed([c.content for c in chunks], input_type="document")
            if chunks
            else []
        )
        record = DocumentRecord(
            doc_id=doc.doc_id,
            source=doc.source,
            title=doc.title,
            content_hash=doc.content_hash,
            source_url=doc.source_url,
            metadata=doc.metadata,
            source_updated_at=doc.updated_at,
            chunks=[
                ChunkRecord(
                    chunk_index=c.index,
                    content=c.content,
                    embedding=v,
                    heading_path=c.heading_path,
                )
                for c, v in zip(chunks, vectors)
            ],
        )
        status = await self._db.upsert_document(record)
        return len(record.chunks), status


async def _main() -> None:
    parser = argparse.ArgumentParser(description="DentAI RAG ingestion")
    parser.add_argument("--full", action="store_true", help="ignore sync cursor and rescan")
    parser.add_argument("--source", action="append", help="limit to source(s): local, help_center")
    parser.add_argument("--init-schema", action="store_true", help="apply sql/001_init_pgvector.sql first")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    db = Database(settings.database_url, settings.db_pool_min_size, settings.db_pool_max_size)
    await db.open()
    embedder = build_embedding_provider(settings)
    try:
        if args.init_schema:
            await db.apply_schema(str(Path(__file__).resolve().parent.parent / "sql" / "001_init_pgvector.sql"))
        report = await Ingestor(db, embedder, settings).run(
            build_connectors(settings, args.source), full=args.full
        )
        print(json.dumps(report, indent=2, default=str))
    finally:
        await embedder.close()
        await db.close()


if __name__ == "__main__":
    asyncio.run(_main())
