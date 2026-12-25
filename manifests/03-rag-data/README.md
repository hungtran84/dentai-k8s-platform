# Layer 03 — Hybrid RAG & Caching (pgvector + BGE-M3 + Valkey)

Provides:
- `pgvector` HNSW + full-text `tsvector` schema (`dental_knowledge_chunks`)
- `BAAI/bge-m3` multilingual dense embedding service
- `BAAI/bge-reranker-v2-m3` cross-encoder reranker service
- Valkey Helm values for session and semantic caching
