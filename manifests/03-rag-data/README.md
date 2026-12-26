# Layer 03 — Hybrid RAG & Caching (pgvector + BGE-M3 + Valkey)

Provides:
- `pgvector` HNSW + full-text `tsvector` schema (`dental_knowledge_chunks`)
- `BAAI/bge-m3` multilingual dense embedding service
- `BAAI/bge-reranker-v2-m3` cross-encoder reranker service
- Valkey Helm values for session and semantic caching

## RAG Service (`rag/`)

The standalone retrieval subsystem lives in [`rag/`](rag/):

- `ack-storage/aurora-pgvector.yaml` — ACK Aurora PostgreSQL Serverless v2 (`minCapacity: 0`, scale-to-zero when idle)
- `ack-storage/valkey-serverless.yaml` — ACK ElastiCache Serverless for Valkey with usage caps
- `workloads/` — schema init Job (Argo CD `PostSync`), RAG service Deployment/Service/HPA/PDB, nightly ingestion CronJob, all scheduled on the `apps-spot` NodePool
- `kustomization.yaml` — ties storage and workloads together (`kubectl apply -k manifests/03-rag-data/rag`)

Application code: [`services/rag-service/`](../../services/rag-service/). Documentation: [`docs/components/rag-service.md`](../../docs/components/rag-service.md).
