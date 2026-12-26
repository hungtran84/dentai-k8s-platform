"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Storage -----------------------------------------------------------
    database_url: str = Field(
        default="postgresql://dentai:dentai@localhost:5432/dentai_rag",
        description="PostgreSQL / Aurora PostgreSQL DSN with pgvector enabled.",
    )
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10
    db_connect_timeout_seconds: int = 10

    valkey_url: str = Field(
        default="",
        description="Valkey / Redis URL (rediss:// for TLS). Empty disables caching.",
    )
    cache_ttl_seconds: int = 3600
    embedding_cache_ttl_seconds: int = 86400
    cache_timeout_seconds: float = 0.5

    # --- Embedding ---------------------------------------------------------
    embedding_provider: Literal["bedrock", "tei", "ollama"] = "tei"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embedding_base_url: str = "http://embeddings-bge-m3.dentai-ai.svc.cluster.local:8080"
    embedding_batch_size: int = 16
    # Optional instruction prefixes (E5 models expect "query: " and "passage: ").
    embedding_query_prefix: str = ""
    embedding_document_prefix: str = ""
    embedding_timeout_seconds: float = 30.0

    # --- Reranking ---------------------------------------------------------
    rerank_provider: Literal["bedrock", "tei", "none"] = "tei"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_base_url: str = "http://reranker-bge-v2-m3.dentai-ai.svc.cluster.local:8080"
    rerank_timeout_seconds: float = 30.0

    aws_region: str = "us-west-2"
    bedrock_embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    bedrock_rerank_model_id: str = "cohere.rerank-v3-5:0"
    ollama_model: str = "bge-m3"

    # --- Retrieval ---------------------------------------------------------
    retrieval_candidates: int = 20
    default_top_k: int = 5
    default_min_score: float = 0.0
    rrf_k: int = 60
    # Diversity: at most this many chunks from the same document in one result set.
    max_chunks_per_doc: int = Field(
        default=2, ge=1, le=20, validation_alias="RAG_MAX_CHUNKS_PER_DOC"
    )
    # Split long compound questions into sub-queries and fuse results with RRF.
    multi_query_enabled: bool = True
    # Follow help-center article links found in the top retrieved chunks and add the
    # best chunk of up to ``linked_article_max`` referenced articles.
    linked_article_expansion: bool = True
    linked_article_source_chunks: int = 3
    linked_article_max: int = 2

    # --- Ingestion ---------------------------------------------------------
    ingest_sources: str = "local"  # comma-separated: local, help_center
    local_docs_path: str = "sample_kb"
    help_center_base_url: str = ""
    help_center_locales: str = "en-us"
    help_center_exclude_categories: str = ""
    chunk_target_tokens: int = 400
    chunk_max_tokens: int = 500
    chunk_overlap_tokens: int = 50
    ingest_on_startup: bool = False

    # --- LLM gateway (LiteLLM proxy -> vLLM) --------------------------------
    litellm_base_url: str = "http://litellm.dentai-ai.svc.cluster.local:4000"
    # Optional; sent as "Authorization: Bearer <key>" when set.
    litellm_api_key: str = ""
    litellm_model: str = "dentai-qwen3-8b"
    # Long enough to cover a vLLM scale-from-zero cold start (GPU node + model load).
    litellm_timeout_seconds: float = 900.0
    # Last 12 messages = ~6 user/assistant turns.
    chat_history_max_messages: int = 12

    log_level: str = "INFO"

    @property
    def ingest_source_list(self) -> list[str]:
        return [s.strip() for s in self.ingest_sources.split(",") if s.strip()]

    @property
    def help_center_locale_list(self) -> list[str]:
        return [s.strip() for s in self.help_center_locales.split(",") if s.strip()]

    @property
    def help_center_excluded_categories(self) -> set[str]:
        return {
            s.strip().lower()
            for s in self.help_center_exclude_categories.split(",")
            if s.strip()
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
