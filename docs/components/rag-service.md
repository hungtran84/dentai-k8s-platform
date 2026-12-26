# RAG Service (Layer 3 Knowledge & Retrieval)

The **RAG service** (`services/rag-service/`) is the Layer 3 **knowledge and retrieval** subsystem of DentAI K8s Platform. It ingests dental product documentation, clinic and lab workflow guides, and patient-education material into **Aurora PostgreSQL (`pgvector`)**, and exposes a small internal API that returns **ranked, cited chunks** to whichever LLM generates the final answer.

---

## Architecture

```text
                         OFFLINE / SCHEDULED (nightly CronJob on apps-spot)
  Help Center JSON API --+
                         +--> Connector --> HTML/Markdown cleanup --> heading-aware
  Markdown knowledge ----+                                            chunking (~400 tokens)
  base (sample_kb)                                                         |
                                                                           v
                                                              Embedding (BGE-M3 / Titan)
                                                                           |
                                                                           v
                                              Aurora PostgreSQL Serverless v2 (pgvector)
                                              kb_documents (content_hash) + kb_chunks
                                              HNSW (vector) + GIN (tsvector) + GIN (metadata)

                         ONLINE (request path)
  AI Orchestrator --POST /v1/retrieve--> RAG service (apps-spot)
       |                                     |-- query embedding (cached in Valkey)
       |                                     |-- hybrid search: dense HNSW + sparse tsvector
       |                                     |-- Reciprocal Rank Fusion -> top 20 candidates
       |                                     |-- reranker -> top_k chunks + citation_url
       v                                     v
  LiteLLM gateway -> vLLM (primary) or Bedrock Nova Lite (fallback)  <--- POST /v1/chat generates the answer
```

### Why RAG is decoupled from the Layer 2 LLM

| Concern | Retrieval (this service) | Generation (Layer 2 / Bedrock) |
|---|---|---|
| Compute | CPU only (`apps-spot`) | GPU (vLLM) or managed API |
| Changes often when | Documents, chunking, embedding model | Prompt, model family, safety policy |
| Output | Ranked chunks with `doc_id`, `score`, `metadata`, `citation_url` | Natural-language answer with citations |
| Scaling driver | Query rate | Token throughput / KV cache |

Because `POST /v1/retrieve` returns plain text chunks plus citations, the caller can send them to **vLLM (MedGemma 2 / Qwen3)** or **AWS Bedrock** without changing the database, ingestion pipeline, or retrieval logic. `POST /v1/chat` does retrieval and generation in one call: it builds a grounded prompt and sends it to the **LiteLLM gateway** (`LITELLM_MODEL: dentai-qwen3-8b`). LiteLLM always tries **vLLM `Qwen3-8B-AWQ`** first and falls back to **Bedrock Nova Lite** only while vLLM is unavailable. The browser **`chat-ui`** (`nginx:alpine`) proxies `/v1/chat` to this service.

!!! note "Embedding model lock-in"
    The vector index is tied to the **embedding** model, not the answering LLM. `kb_chunks.embedding` is `vector(384)` for the default self-hosted `intfloat/multilingual-e5-small` model (use `vector(1024)` for BGE-M3 or Titan Text Embeddings V2). Changing the embedding model or dimension requires a schema change and a full re-index, which is why raw source snapshots should be kept for replay.

---

## API

| Method & path | Purpose |
|---|---|
| `GET /healthz` | Liveness |
| `GET /readyz` | Readiness (PostgreSQL reachable; Valkey reported but optional) |
| `POST /v1/retrieve` | Hybrid retrieval for a query |
| `POST /v1/chat` | Retrieve context, then generate a cited answer in the question language via the LiteLLM gateway |
| `POST /v1/ingest` | Trigger incremental (or `full`) ingestion from configured sources |
| `GET /v1/stats` | Document and chunk counts |

Example retrieval request:

```bash
curl -s http://rag-service.dentai-ai.svc.cluster.local:8080/v1/retrieve \
  -H 'content-type: application/json' \
  -d '{
        "query": "The intraoral scanner lost Wi-Fi during scanning. Is the scan data lost?",
        "filters": {"product": "intraoral-scanner", "lang": "en"},
        "top_k": 5,
        "min_score": 0.2
      }'
```

Example response (abridged):

```json
{
  "query": "The intraoral scanner lost Wi-Fi during scanning. Is the scan data lost?",
  "chunks": [
    {
      "doc_id": "kb-scanner-wifi-disconnect",
      "chunk_id": 2,
      "title": "Intraoral Scanner Wi-Fi Disconnects During Scanning",
      "heading_path": "Intraoral Scanner Wi-Fi Disconnects During Scanning > Is scan data lost?",
      "content": "No. Acquired scan data is written continuously to local storage ...",
      "score": 0.93,
      "rrf_score": 0.0325,
      "metadata": {"product": "intraoral-scanner", "lang": "en"},
      "citation_url": "https://example.com/dentai/kb/scanner-wifi-disconnect"
    }
  ],
  "candidates": 12,
  "reranked": true,
  "cache_hit": false,
  "took_ms": 84.2
}
```

`score` is the reranker relevance score when reranking is enabled; otherwise it is the cosine similarity. If no chunk passes `min_score`, `chunks` is empty and the orchestrator should answer that no supporting documentation was found instead of letting the LLM guess.

---

## Ingestion Pipeline

1. **Connectors** pull documents from each configured source (`INGEST_SOURCES`):
    - `HelpCenterConnector` — generic **Zendesk-compatible Help Center REST JSON API** (`/api/v2/help_center/{locale}/categories.json`, `sections.json`, `articles.json`). Articles arrive as clean HTML with `id`, `title`, `html_url`, `updated_at`, and `label_names`; categories and sections become `product` / `category` / `section` metadata. Incremental runs only process articles with `updated_at` newer than the stored sync cursor; full runs also prune articles that disappeared from the source. Categories such as video-only archives can be excluded with `HELP_CENTER_EXCLUDE_CATEGORIES`.
    - `LocalDocsConnector` — Markdown / text files, with optional YAML front matter (`doc_id`, `title`, `product`, `lang`, `doc_type`, `source_url`). `services/rag-service/sample_kb/` ships a neutral dental sample knowledge base for out-of-the-box testing. PDFs exported by documentation teams can be converted to Markdown (for example with Docling) and dropped into the same directory or an S3-synced volume.
2. **Cleanup** converts HTML to Markdown while preserving headings, lists, and tables, and drops scripts and embedded media.
3. **Heading-aware chunking** splits on Markdown headings, packs paragraphs of the same section to about **400 tokens** (hard cap **500**), and carries about **50 tokens** of overlap between consecutive chunks. Each chunk stores its `heading_path` for context and citations.
4. **Incremental diff** compares a SHA-256 `content_hash` of each document with `kb_documents`. Unchanged documents are skipped entirely (no embedding calls). Changed documents have their old chunks deleted and new chunks inserted **in a single transaction**.
5. **Embedding** uses the configured provider and writes vectors into `kb_chunks`.

---

## Hybrid Search

A single SQL statement (`app/db.py`) runs both retrieval legs and fuses them:

| Stage | Implementation |
|---|---|
| Metadata filter | `metadata @> '{...}'::jsonb` using the GIN `jsonb_path_ops` index (`product`, `lang`, `doc_type`) |
| Dense leg | `ORDER BY embedding <=> query_vector` using the **HNSW** index (`vector_cosine_ops`) |
| Sparse leg | `tsvector @@ websearch_to_tsquery('simple', query)` ranked by `ts_rank_cd`, using the **GIN** index — strong on product names and error codes |
| Fusion | **Reciprocal Rank Fusion**: `sum(1 / (60 + rank))` across both legs, top 20 candidates |
| Rerank | Cross-encoder (`bge-reranker-v2-m3` on TEI) or Cohere Rerank on Bedrock reorders candidates; top `top_k` returned |
| Cache | Valkey caches query embeddings and retrieval results; the index version is bumped after ingestion so stale results expire naturally |

If the reranker is unavailable, the service falls back to the fused RRF order scored by cosine similarity. If Valkey is unavailable, requests bypass the cache.

### Provider options

| Setting | Values | Notes |
|---|---|---|
| `EMBEDDING_PROVIDER` | `tei`, `bedrock`, `ollama` | TEI serves `BAAI/bge-m3` in-cluster; Bedrock uses `amazon.titan-embed-text-v2:0`; Ollama is convenient for local MacBook development |
| `RERANK_PROVIDER` | `tei`, `bedrock`, `none` | TEI serves `BAAI/bge-reranker-v2-m3`; Bedrock uses `cohere.rerank-v3-5:0` |

---

## Cost-Optimized EKS Deployment

| Component | Manifest | Cost lever |
|---|---|---|
| `apps-spot` Karpenter NodePool (Graviton `arm64` CPU Spot) | `manifests/01-infra-gpu/karpenter-nodepool-apps-spot.yaml`, `karpenter-ec2nodeclass-apps-spot.yaml` | Spot pricing for CPU workloads; consolidates when empty or underutilized after 2 minutes |
| Aurora PostgreSQL Serverless v2 (`pgvector`) via ACK | `manifests/03-rag-data/rag/ack-storage/aurora-pgvector.yaml` | `minCapacity: 0` with `secondsUntilAutoPause: 300` pauses compute after 5 idle minutes; `maxCapacity: 4` caps bursts |
| ElastiCache Serverless for Valkey via ACK | `manifests/03-rag-data/rag/ack-storage/valkey-serverless.yaml` | No nodes to provision; `cacheUsageLimits` cap storage at 2 GB and 5,000 ECPU/s |
| RAG service Deployment, Service, HPA, PDB | `manifests/03-rag-data/rag/workloads/rag-service-deployment.yaml` | Pinned to `apps-spot`; spread across zones and hosts for Spot resilience |
| Nightly ingestion CronJob | `manifests/03-rag-data/rag/workloads/rag-ingestion-cronjob.yaml` | Runs on `apps-spot`, `concurrencyPolicy: Forbid` |
| Schema init Job (Argo CD `PostSync`) | `manifests/03-rag-data/rag/workloads/pgvector-init-job.yaml` | Runs on `apps-spot` |

All RAG pods select the pool with:

```yaml
nodeSelector:
  workloads/nodepool: apps-spot
  karpenter.sh/capacity-type: spot
tolerations:
  - key: workloads/nodepool
    operator: Equal
    value: apps-spot
    effect: NoSchedule
```

!!! note "Serverless behaviour"
    Aurora Serverless v2 with `minCapacity: 0` pauses compute when idle, so the first query after a pause pays a resume delay (typically on the order of 15 seconds); storage is still billed while paused. ElastiCache Serverless has no provisioned nodes and scales with usage, but it keeps a minimum storage charge, so it reduces idle cost rather than reaching absolute zero. The RAG service treats Valkey as optional and keeps serving if the cache is unavailable.

Data safety: the Aurora `DBCluster` and `DBInstance`, the subnet group, and the Valkey cache carry `argocd.argoproj.io/sync-options: Prune=false`, and the cluster sets `rds.services.k8s.aws/skip-final-snapshot: "false"` plus `deletionProtection: true`.

The boundary with Terraform stays clean: Terraform owns VPC, subnets, security groups, and the IAM roles for the ACK controllers; ACK declares the RAG database and cache in Git so they follow the lifecycle of the AI platform.

---

## Deployment

```bash
# 1. Layer 1: apps-spot CPU pool
kubectl apply -f manifests/01-infra-gpu/karpenter-ec2nodeclass-apps-spot.yaml
kubectl apply -f manifests/01-infra-gpu/karpenter-nodepool-apps-spot.yaml

# 2. Build and push the multi-arch image (apps-spot nodes are arm64)
docker buildx build --platform linux/arm64,linux/amd64 \
  -t ghcr.io/hungtran84/dentai-rag-service:0.1.0 --push services/rag-service

# 3. Fill in subnet IDs and security group IDs in ack-storage/*.yaml, then create secrets
kubectl -n dentai-ai create secret generic dentai-rag-db-credentials \
  --from-literal=database_url='postgresql://USER:PASSWORD@AURORA_WRITER_ENDPOINT:5432/dentai_rag?sslmode=require'
kubectl -n dentai-ai create secret generic dentai-rag-cache-credentials \
  --from-literal=valkey_url='rediss://VALKEY_SERVERLESS_ENDPOINT:6379'

# 4. Deploy storage + workloads (schema init runs as an Argo CD PostSync hook,
#    or immediately when applied with kubectl)
kubectl apply -k manifests/03-rag-data/rag

# 5. Seed the sample knowledge base and query it
kubectl -n dentai-ai create job --from=cronjob/rag-ingestion rag-ingestion-manual
kubectl -n dentai-ai port-forward svc/rag-service 8080:8080
curl -s localhost:8080/v1/retrieve -H 'content-type: application/json' \
  -d '{"query": "What should a patient avoid in the first 24 hours after an extraction?"}'
```

The equivalent Make targets are `make deploy-apps-spot` and `make deploy-rag-service`.

---

## Local Testing with OrbStack (MacBook)

The RAG stack runs on CPU only, so it can be developed locally without any GPU:

```bash
cd services/rag-service

# Embeddings via Ollama on the host (default in docker-compose.yml)
ollama pull bge-m3
docker compose up --build

curl -s localhost:8088/v1/ingest -H 'content-type: application/json' -d '{}'
curl -s localhost:8088/v1/retrieve -H 'content-type: application/json' \
  -d '{"query": "scanner lost Wi-Fi during scanning, is data lost?"}'
```

Unit tests (chunking, RRF fusion, hash-based incremental diff, connectors, API):

```bash
cd services/rag-service
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
```
