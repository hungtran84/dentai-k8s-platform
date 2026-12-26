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


# --- 0.1.3: diversity, multi-clause splitting, RRF fusion, strict grounding ----
from app.main import (  # noqa: E402
    RETRIEVAL_VERSION,
    diversify_chunks,
    fuse_query_results,
    normalize_content,
    split_sub_queries,
)

HARD_QUERY = (
    "Our clinic uses an i900 Mobility scanner on a hospital enterprise Wi-Fi (2.4 GHz) "
    "and it keeps disconnecting mid-scan. Will we lose the scan data already captured, "
    "what exact Wi-Fi requirements do we need to change, and if we also start seeing "
    "accuracy issues afterward, how should we recalibrate the i900?"
)


def _row(cid: int, doc: str, content: str, cos: float = 0.5) -> dict[str, Any]:
    return {
        "id": cid, "doc_id": doc, "chunk_index": 0, "title": f"Title {doc}", "heading_path": "",
        "content": content, "citation_url": None, "metadata": {"lang": "en-us"},
        "rrf_score": 0.03, "cosine_similarity": cos,
    }


def test_normalize_content_collapses_whitespace_and_case():
    assert normalize_content("  Use  5 GHz\n\nWi-Fi\t") == "use 5 ghz wi-fi"


def test_diversify_drops_identical_content_across_documents():
    scored = [
        (_row(1, "doc-en", "Restart the scanner and reconnect to Wi-Fi."), 0.9),
        (_row(2, "doc-en-copy", "restart the scanner\n and   reconnect to wi-fi. "), 0.8),
        (_row(3, "doc-b", "Use the 5 GHz band."), 0.7),
    ]
    picked = diversify_chunks(scored, top_k=3, max_chunks_per_doc=2)
    assert [r["id"] for r, _ in picked] == [1, 3]


def test_diversify_caps_chunks_per_document_and_fills_top_k():
    scored = [
        (_row(1, "quality", "quality part 1"), 0.9),
        (_row(2, "quality", "quality part 2"), 0.85),
        (_row(3, "quality", "quality part 3"), 0.8),
        (_row(4, "quality", "quality part 4"), 0.75),
        (_row(5, "wifi-specs", "WPA2/WPA3-Personal AES"), 0.7),
        (_row(6, "calibration", "Calibrate every 90 days"), 0.6),
    ]
    picked = diversify_chunks(scored, top_k=4, max_chunks_per_doc=2)
    ids = [r["id"] for r, _ in picked]
    assert ids == [1, 2, 5, 6]
    docs = [r["doc_id"] for r, _ in picked]
    assert docs.count("quality") == 2


def test_diversify_respects_min_score():
    scored = [(_row(1, "a", "x"), 0.9), (_row(2, "b", "y"), 0.2)]
    assert [r["id"] for r, _ in diversify_chunks(scored, 5, 2, min_score=0.5)] == [1]


def test_split_sub_queries_keeps_full_query_first_and_splits_compound_question():
    parts = split_sub_queries(HARD_QUERY)
    assert parts[0] == HARD_QUERY
    joined = " || ".join(parts[1:]).lower()
    assert "lose the scan data" in joined
    assert "wi-fi requirements" in joined
    assert "recalibrate" in joined
    assert 3 <= len(parts) <= 5
    # Product context from the first sentence is carried into clauses lacking it.
    data_loss = next(p for p in parts[1:] if "lose the scan data" in p)
    assert "i900" in data_loss.lower()
    # The conditional "and if ... afterward, how ..." stays one sub-question.
    calib = next(p for p in parts[1:] if "recalibrate" in p)
    assert "accuracy issues" in calib


def test_split_sub_queries_leaves_short_queries_untouched():
    assert split_sub_queries("scanner wifi drops") == ["scanner wifi drops"]
    ko = "구강 스캐너가 스캔 중에 Wi-Fi 연결이 계속 끊깁니다. 무엇을 확인해야 하나요?"
    assert split_sub_queries(ko) == [ko]
    long_single = (
        "Please explain in detail how the intraoral scanner connects to the clinic network "
        "when the laptop is started for the first time in the morning"
    )
    assert len(long_single) >= 90
    assert split_sub_queries(long_single) == [long_single]


def test_fuse_query_results_rrf_promotes_chunks_found_by_several_sub_queries():
    full = [_row(1, "a", "a1"), _row(2, "b", "b1"), _row(3, "c", "c1")]
    sub = [_row(3, "c", "c1"), _row(4, "d", "d1")]
    fused = fuse_query_results([full, sub], k=60)
    ids = [r["id"] for r, _ in fused]
    assert ids[0] == 3  # rank 3 in full + rank 1 in sub beats rank 1 only in full
    scores = {r["id"]: s for r, s in fused}
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert scores[1] == pytest.approx(1 / 61)
    assert set(ids) == {1, 2, 3, 4}
    assert fused[0][0]["rrf_score"] == pytest.approx(scores[3])


class MultiQueryDB(FakeDB):
    """Returns overlapping candidates; the calibration doc only shows up for a sub-query."""

    async def hybrid_search(self, query_embedding, query_text, filters=None, candidates=20, rrf_k=60):
        self.calls.append({"query": query_text, "candidates": candidates})
        quality = [
            _row(1, "quality", "Poor scan quality: check lighting.", 0.80),
            _row(2, "quality", "Poor scan quality: clean the mirror.", 0.78),
            _row(3, "quality", "Poor scan quality: check lighting.", 0.77),  # duplicate content
            _row(4, "quality", "Poor scan quality: update firmware.", 0.76),
        ]
        if "recalibrate" in query_text.lower() and query_text != HARD_QUERY:
            return [_row(10, "calibration", "Scanner Calibration: run Calibrate now.", 0.7), *quality]
        if "wi-fi requirements" in query_text.lower() and query_text != HARD_QUERY:
            return [_row(20, "wifi-specs", "Use WPA2/WPA3-Personal with AES.", 0.7), *quality]
        return quality + [_row(5, "mobility", "i900 Mobility disconnects on enterprise Wi-Fi.", 0.6)]


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        self.batches: list[list[str]] = []

    async def embed(self, texts, input_type="document"):
        self.batches.append(list(texts))
        return await super().embed(texts, input_type)


def _wire(client, db, embedder):
    app = client.app
    app.state.db = db
    settings = Settings(valkey_url="", ingest_sources="local", rerank_provider="none")
    app.state.settings = settings
    app.state.retriever = main_module.Retriever(db, Cache(""), embedder, FakeRerankerNone(), settings)


class FakeRerankerNone:
    name = "none"

    async def rerank(self, query, documents, top_n):
        raise AssertionError("reranker disabled")

    async def close(self):
        pass


def test_retrieve_multi_clause_query_batches_embedding_and_diversifies(client):
    db, emb = MultiQueryDB(), CountingEmbedder()
    _wire(client, db, emb)
    resp = client.post("/v1/retrieve", json={"query": HARD_QUERY, "top_k": 8, "rerank": False})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    docs = [c["doc_id"] for c in body["chunks"]]
    assert "calibration" in docs and "wifi-specs" in docs and "mobility" in docs
    assert docs.count("quality") <= 2
    contents = [normalize_content(c["content"]) for c in body["chunks"]]
    assert len(contents) == len(set(contents))
    # One batched embedding call for [full query, *sub-queries].
    assert len(emb.batches) == 1 and emb.batches[0][0] == HARD_QUERY and len(emb.batches[0]) >= 3
    assert len(db.calls) == len(emb.batches[0])
    assert all(c["candidates"] >= 32 for c in db.calls)


def test_retrieve_short_query_uses_single_search_and_wider_pool(client):
    db, emb = MultiQueryDB(), CountingEmbedder()
    _wire(client, db, emb)
    resp = client.post("/v1/retrieve", json={"query": "scanner wifi drops", "top_k": 3, "rerank": False})
    assert resp.status_code == 200
    assert len(db.calls) == 1
    assert db.calls[0]["candidates"] == 24
    docs = [c["doc_id"] for c in resp.json()["chunks"]]
    assert docs.count("quality") <= 2


def test_max_chunks_per_doc_override_per_request(client):
    db, emb = MultiQueryDB(), CountingEmbedder()
    _wire(client, db, emb)
    resp = client.post(
        "/v1/retrieve",
        json={"query": "scanner wifi drops", "top_k": 4, "rerank": False, "max_chunks_per_doc": 4},
    )
    docs = [c["doc_id"] for c in resp.json()["chunks"]]
    assert docs.count("quality") == 3  # duplicate-content chunk still removed


def test_retrieval_cache_key_includes_retrieval_version():
    import inspect

    src = inspect.getsource(main_module.Retriever.retrieve)
    assert '"rv": RETRIEVAL_VERSION' in src
    assert '"mpd": max_per_doc' in src
    assert RETRIEVAL_VERSION != ""


def test_chat_system_prompt_enforces_strict_grounding(client, monkeypatch):
    captured: dict[str, Any] = {}

    async def fake_call(settings, payload):
        captured.update(payload)
        return {"choices": [{"message": {"content": "ok [1]"}}], "usage": {}}

    monkeypatch.setattr(main_module, "call_litellm", fake_call)
    resp = client.post("/v1/chat", json={"query": HARD_QUERY, "top_k": 8})
    assert resp.status_code == 200
    system = captured["messages"][0]["content"]
    assert "EVERY sub-question" in system
    assert "NEVER infer, assume or extrapolate" in system
    assert "does not specify that detail" in system
    assert "exact technical specifications" in system
    assert "matching the exact numbered context chunks" in system


# --- Linked-article expansion -------------------------------------------------
from app.main import linked_article_doc_ids, merge_linked_chunks  # noqa: E402


def test_linked_article_doc_ids_keeps_locale_and_skips_present_docs():
    rows = [
        {
            "doc_id": "hc:en-us:100",
            "content": "Refer to [Guide](https://help.example.com/hc/en-us/articles/200-specs) and "
            "[self](https://help.example.com/hc/en-us/articles/100).",
        },
        {"doc_id": "hc:ko:300", "content": "자세한 내용은 참고: [x](https://help.example.com/hc/ko/articles/400)"},
        {"doc_id": "hc:ko:301", "content": "- [incidental](https://help.example.com/hc/ko/articles/401)"},
        {"doc_id": "kb-local", "content": "[y](https://help.example.com/hc/en-us/articles/500)"},
    ]
    assert linked_article_doc_ids(rows) == ["hc:en-us:200", "hc:ko:400"]
    assert linked_article_doc_ids(rows, limit=1) == ["hc:en-us:200"]


def test_merge_linked_chunks_replaces_duplicate_document_slot():
    picked = [
        (_row(1, "faq", "faq"), 0.9),
        (_row(2, "settings", "settings a"), 0.8),
        (_row(3, "settings", "settings b"), 0.7),
    ]
    linked = [_row(9, "wifi-guide", "WPA2/WPA3-Personal, 5 GHz", 0.86)]
    merged = merge_linked_chunks(picked, linked, top_k=3, max_chunks_per_doc=2)
    assert [r["doc_id"] for r, _ in merged] == ["faq", "settings", "wifi-guide"]


class LinkedDB(MultiQueryDB):
    async def hybrid_search(self, query_embedding, query_text, filters=None, candidates=20, rrf_k=60):
        rows = await super().hybrid_search(query_embedding, query_text, filters, candidates, rrf_k)
        rows = [dict(r) for r in rows]
        for r in rows:
            if r["doc_id"] == "mobility":
                r["doc_id"] = "hc:en-us:100"
                r["content"] = r["content"] + " See [Guide](https://help.example.com/hc/en-us/articles/900)."
        return rows

    async def chunks_for_articles(self, doc_ids, query_embedding):
        self.linked_calls = getattr(self, "linked_calls", []) + [list(doc_ids)]
        return [
            _row(90, "hc:en-us:900", "Recommended: 5 GHz / 6 GHz, WPA2-Personal AES, above -60 dBm.", 0.86),
            _row(91, "hc:en-us:900", "Dedicated network setup.", 0.80),
        ]


def test_retrieve_expands_linked_articles(client):
    db, emb = LinkedDB(), CountingEmbedder()
    _wire(client, db, emb)
    resp = client.post("/v1/retrieve", json={"query": HARD_QUERY, "top_k": 8, "rerank": False})
    assert resp.status_code == 200, resp.text
    chunks = resp.json()["chunks"]
    docs = [c["doc_id"] for c in chunks]
    assert "hc:en-us:900" in docs
    assert docs.count("hc:en-us:900") == 2  # up to max_chunks_per_doc
    assert len(chunks) <= 8
    assert db.linked_calls and db.linked_calls[0] == ["hc:en-us:900"]
