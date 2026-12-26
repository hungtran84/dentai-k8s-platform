"""Unit tests for the DentAI RAG service (no external services required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cache import Cache
from app.config import Settings
from app.db import diff_documents, reciprocal_rank_fusion, vector_literal
from app.ingest import (
    HelpCenterConnector,
    LocalDocsConnector,
    SourceDocument,
    chunk_markdown,
    estimate_tokens,
    html_to_markdown,
    split_front_matter,
)
from app import main as main_module

SAMPLE_KB = Path(__file__).resolve().parent.parent / "sample_kb"


# --- Chunking ---------------------------------------------------------------
def _long_paragraph(words: int, seed: str) -> str:
    return " ".join(f"{seed}{i}" for i in range(words)) + "."


def test_chunker_respects_max_tokens_and_tracks_headings():
    md = (
        "# Scanner Guide\n\nIntro paragraph about the scanner.\n\n"
        "## Connectivity\n\n" + "\n\n".join(_long_paragraph(60, "wifi") for _ in range(6)) + "\n\n"
        "## Cleaning\n\n" + "\n\n".join(_long_paragraph(60, "clean") for _ in range(4))
    )
    chunks = chunk_markdown(md, target_tokens=400, max_tokens=500, overlap_tokens=50)
    assert len(chunks) >= 3
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        # Overlap adds at most ~50 tokens on top of the max.
        assert estimate_tokens(c.content) <= 500 + 60, estimate_tokens(c.content)
    paths = {c.heading_path for c in chunks}
    assert "Scanner Guide > Connectivity" in paths
    assert "Scanner Guide > Cleaning" in paths


def test_chunker_adds_overlap_within_section():
    md = "# T\n\n" + "\n\n".join(_long_paragraph(120, f"p{n}w") for n in range(6))
    chunks = chunk_markdown(md, target_tokens=300, max_tokens=400, overlap_tokens=50)
    assert len(chunks) >= 2
    prev_tail = chunks[0].content.split()[-5:]
    assert " ".join(prev_tail) in chunks[1].content


def test_chunker_keeps_short_document_as_single_chunk():
    chunks = chunk_markdown("# Title\n\nShort body text about post-extraction care.")
    assert len(chunks) == 1
    assert "post-extraction" in chunks[0].content


def test_chunker_ignores_headings_inside_code_blocks():
    md = "# Real\n\n```\n# not a heading\n```\n\nBody."
    chunks = chunk_markdown(md)
    assert len(chunks) == 1
    assert chunks[0].heading_path == "Real"


def test_front_matter_and_html_cleanup():
    meta, body = split_front_matter("---\ntitle: Hello\nproduct: scanner\n---\n# Hello\n\nBody")
    assert meta["product"] == "scanner"
    assert body.startswith("# Hello")
    md = html_to_markdown(
        "<h2>Steps</h2><p>Restart the <strong>scanner</strong>.</p>"
        "<ul><li>One</li><li>Two</li></ul><script>alert(1)</script>"
    )
    assert "## Steps" in md
    assert "**scanner**" in md
    assert "alert" not in md


# --- RRF --------------------------------------------------------------------
def test_rrf_rewards_documents_ranked_high_in_both_lists():
    dense = ["a", "b", "c"]
    sparse = ["c", "a", "d"]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    ids = [doc for doc, _ in fused]
    assert ids[0] == "a"  # rank 1 + rank 2 beats c (rank 3 + rank 1)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["d"] == pytest.approx(1 / 63)
    assert set(ids) == {"a", "b", "c", "d"}


def test_rrf_empty():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_vector_literal():
    assert vector_literal([0.5, -1, 2.0]) == "[0.5,-1,2]"


# --- Incremental diff -------------------------------------------------------
def test_hash_based_incremental_diff():
    existing = {"a": "h1", "b": "h2", "c": "h3"}
    incoming = {"a": "h1", "b": "h2-changed", "d": "h4"}
    new, changed, unchanged = diff_documents(incoming, existing)
    assert new == ["d"]
    assert changed == ["b"]
    assert unchanged == ["a"]


def test_content_hash_changes_only_when_content_changes():
    d1 = SourceDocument("x", "local", "T", "body")
    d2 = SourceDocument("x", "local", "T", "body")
    d3 = SourceDocument("x", "local", "T", "body v2")
    assert d1.content_hash == d2.content_hash
    assert d1.content_hash != d3.content_hash


# --- Connectors -------------------------------------------------------------
async def test_local_docs_connector_reads_sample_kb():
    result = await LocalDocsConnector(SAMPLE_KB).fetch()
    assert len(result.documents) >= 4
    assert result.seen_doc_ids == {d.doc_id for d in result.documents}
    doc = next(d for d in result.documents if d.doc_id == "kb-scanner-wifi-disconnect")
    assert doc.metadata["product"] == "intraoral-scanner"
    assert doc.source_url.startswith("https://example.com/")
    assert not doc.content.startswith("---")


def _help_center_transport(articles: list[dict[str, Any]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/categories.json"):
            return httpx.Response(200, json={"categories": [
                {"id": 1, "name": "Intraoral Scanners"},
                {"id": 2, "name": "Media Archive"},
            ], "next_page": None})
        if path.endswith("/sections.json"):
            return httpx.Response(200, json={"sections": [
                {"id": 10, "name": "Troubleshooting", "category_id": 1},
                {"id": 20, "name": "Videos", "category_id": 2},
            ], "next_page": None})
        if path.endswith("/articles.json"):
            return httpx.Response(200, json={"articles": articles, "next_page": None})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


ARTICLES = [
    {
        "id": 101,
        "title": "Scanner disconnects",
        "body": "<h2>Reconnect</h2><p>Scan data is saved locally while scanning continues later on.</p>",
        "html_url": "https://help.example.com/hc/en-us/articles/101",
        "section_id": 10,
        "updated_at": "2026-12-01T10:00:00Z",
        "label_names": ["wifi"],
    },
    {
        "id": 102,
        "title": "Old article",
        "body": "<p>Older content that has not changed recently and is long enough to keep.</p>",
        "html_url": "https://help.example.com/hc/en-us/articles/102",
        "section_id": 10,
        "updated_at": "2026-10-01T10:00:00Z",
    },
    {
        "id": 103,
        "title": "Video",
        "body": "<p>watch</p>",
        "html_url": "https://help.example.com/hc/en-us/articles/103",
        "section_id": 20,
        "updated_at": "2026-12-02T10:00:00Z",
    },
]


async def test_help_center_full_sync_snapshot_and_exclusions():
    client = httpx.AsyncClient(transport=_help_center_transport(ARTICLES))
    conn = HelpCenterConnector(
        "https://help.example.com", "en-us", exclude_categories={"media archive"}, client=client
    )
    result = await conn.fetch(since=None)
    assert {d.doc_id for d in result.documents} == {"hc:en-us:101", "hc:en-us:102"}
    assert result.seen_doc_ids == {"hc:en-us:101", "hc:en-us:102"}
    first = result.documents[0]
    assert "## Reconnect" in first.content
    assert first.metadata["product"] == "intraoral-scanners"
    assert first.metadata["category"] == "Intraoral Scanners"


async def test_help_center_incremental_sync_filters_by_updated_at():
    from app.ingest import parse_datetime

    client = httpx.AsyncClient(transport=_help_center_transport(ARTICLES))
    conn = HelpCenterConnector("https://help.example.com", "en-us", client=client)
    result = await conn.fetch(since=parse_datetime("2026-11-01T00:00:00Z"))
    assert [d.doc_id for d in result.documents] == ["hc:en-us:101"]
    assert result.seen_doc_ids is None  # incremental runs never prune
    assert result.max_updated_at == parse_datetime("2026-12-02T10:00:00Z")


# --- Cache fallback ---------------------------------------------------------
async def test_cache_disabled_is_noop():
    cache = Cache("")
    assert not cache.enabled
    assert await cache.get_json("k") is None
    await cache.set_json("k", {"a": 1})


async def test_cache_unavailable_falls_back_gracefully():
    cache = Cache("redis://127.0.0.1:1/0", timeout_seconds=0.2)
    assert await cache.get_json("k") is None
    await cache.set_json("k", {"a": 1})
    assert await cache.ping() is False
    await cache.close()


# --- API --------------------------------------------------------------------
class FakeDB:
    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    async def ping(self):
        return True

    async def hybrid_search(self, query_embedding, query_text, filters=None, candidates=20, rrf_k=60):
        self.calls.append({"filters": filters, "candidates": candidates})
        return [
            {
                "id": 1, "doc_id": "kb-a", "chunk_index": 0, "title": "A", "heading_path": "A > X",
                "content": "weak match", "citation_url": "https://example.com/a",
                "metadata": {"product": "intraoral-scanner"}, "rrf_score": 0.032, "cosine_similarity": 0.55,
            },
            {
                "id": 2, "doc_id": "kb-b", "chunk_index": 0, "title": "B", "heading_path": "B",
                "content": "strong match", "citation_url": "https://example.com/b",
                "metadata": {"product": "intraoral-scanner"}, "rrf_score": 0.030, "cosine_similarity": 0.50,
            },
        ]

    async def stats(self):
        return {"documents": 2, "chunks": 2}


class FakeEmbedder:
    name = "fake"

    async def embed(self, texts: Sequence[str], input_type: str = "document"):
        return [[0.1] * 1024 for _ in texts]

    async def close(self):
        pass


class FakeReranker:
    name = "fake"

    async def rerank(self, query, documents, top_n):
        # Reverse the RRF order: second candidate becomes best.
        return [(1, 0.91), (0, 0.12)][:top_n]

    async def close(self):
        pass


class FakeIngestor:
    running = False

    def __init__(self):
        self.runs = []

    async def run(self, connectors, full=False):
        self.runs.append((len(connectors), full))
        return {"sources": {"local": {"created": 4}}}


class NoopConn:
    source = "local"


@pytest.fixture
def client(monkeypatch):
    settings = Settings(valkey_url="", ingest_sources="local")
    app = main_module.app
    app.state.settings = settings
    app.state.db = FakeDB()
    app.state.cache = Cache("")
    app.state.retriever = main_module.Retriever(
        app.state.db, app.state.cache, FakeEmbedder(), FakeReranker(), settings
    )
    app.state.ingestor = FakeIngestor()
    app.state.background_tasks = set()
    monkeypatch.setattr(main_module, "build_connectors", lambda s, sources=None: [NoopConn()])
    # No context manager: skip lifespan so tests never touch real Postgres.
    return TestClient(app)


def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["database"] is True


def test_retrieve_reranks_and_returns_citations(client):
    resp = client.post(
        "/v1/retrieve",
        json={"query": "scanner wifi lost", "filters": {"product": "intraoral-scanner"}, "top_k": 2},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["reranked"] is True
    assert [c["doc_id"] for c in body["chunks"]] == ["kb-b", "kb-a"]
    top = body["chunks"][0]
    assert top["score"] == pytest.approx(0.91)
    assert top["citation_url"] == "https://example.com/b"
    assert client.app.state.db.calls[0]["filters"] == {"product": "intraoral-scanner"}


def test_retrieve_min_score_filters_low_relevance(client):
    resp = client.post("/v1/retrieve", json={"query": "scanner", "min_score": 0.5})
    assert [c["doc_id"] for c in resp.json()["chunks"]] == ["kb-b"]


def test_retrieve_without_rerank_uses_cosine_score(client):
    resp = client.post("/v1/retrieve", json={"query": "scanner", "rerank": False, "top_k": 1})
    body = resp.json()
    assert body["reranked"] is False
    assert body["chunks"][0]["doc_id"] == "kb-a"
    assert body["chunks"][0]["score"] == pytest.approx(0.55)


def test_retrieve_validates_input(client):
    assert client.post("/v1/retrieve", json={"query": ""}).status_code == 422
    assert client.post("/v1/retrieve", json={"query": "x", "top_k": 99}).status_code == 422


def test_ingest_endpoint(client):
    resp = client.post("/v1/ingest", json={"full": True})
    assert resp.status_code == 200
    assert resp.json()["status"] == "completed"
    assert client.app.state.ingestor.runs == [(1, True)]


def test_stats(client):
    assert client.get("/v1/stats").json() == {"documents": 2, "chunks": 2}


# --- Chat -------------------------------------------------------------------
def test_chat_grounds_answer_and_caps_history(client, monkeypatch):
    captured: dict[str, Any] = {}

    async def fake_call(settings, payload):
        captured.update(payload)
        return {
            "choices": [{"message": {"content": "<think>hidden</think>Check the 5 GHz band [1]."}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112},
        }

    monkeypatch.setattr(main_module, "call_litellm", fake_call)
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(16)]
    resp = client.post(
        "/v1/chat",
        json={"query": "scanner wifi drops", "top_k": 2, "history": history},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["answer"] == "Check the 5 GHz band [1]."
    assert [s["index"] for s in body["sources"]] == [1, 2]
    assert body["model"] == "dentai-qwen3-8b"
    assert body["usage"]["total_tokens"] == 112
    assert {"retrieve_ms", "llm_ms", "total_ms"} <= body.keys()

    msgs = captured["messages"]
    assert msgs[0]["role"] == "system" and "[1]" in msgs[0]["content"]
    assert [m["content"] for m in msgs[1:-1]] == [f"m{i}" for i in range(4, 16)]
    assert msgs[-1] == {"role": "user", "content": "scanner wifi drops"}
    assert captured["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured["temperature"] == 0.2 and captured["max_tokens"] == 1024


def test_chat_validates_input(client):
    assert client.post("/v1/chat", json={"query": ""}).status_code == 422
    assert client.post("/v1/chat", json={"query": "x", "history": [{"role": "bot", "content": "y"}]}).status_code == 422
