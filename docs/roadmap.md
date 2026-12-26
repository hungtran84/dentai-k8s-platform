# 4-Week MVP to Production Roadmap

| Phase | Timeline | Key Deliverables | Exit Criteria |
|---|---|---|---|
| **Phase 1: Foundation & Spot GPU** | Week 1 | Namespaces, NetworkPolicies, IRSA, S3 weight cache, Karpenter GPU Spot NodePool, vLLM `MedGemma 2 E4B` | vLLM serves OpenAI-compatible API from regional ECR image + S3 weights; clean cold start measured at ~8.5 min |
| **Phase 2: Hybrid RAG & Guardrails** | Week 2 | RAG service (`POST /v1/retrieve`) with Help Center / Markdown ingestion, ACK Aurora Serverless v2 `pgvector` + Valkey Serverless on `apps-spot`, `pgvector` HNSW + BM25 schema, `BGE-M3` + `bge-reranker-v2-m3`, Microsoft Presidio PHI masking, red-flag clinical rules | 100% red-flag escalation & PHI redaction on test suite; grounded citations returned |
| **Phase 3: Orchestrator, SSE & Observability** | Week 3 | FastAPI AI Orchestrator, SSE Ingress/Gateway, Valkey cache, Prometheus/Grafana vLLM dashboard, Langfuse tracing | p95 TTFT < 1.5s; end-to-end traces visible in Langfuse with zero raw PHI |
| **Phase 4: Clinical Eval & Prod Hardening** | Week 4 | 100-case dental golden-set evaluation, load testing, HPA tuning, 24/7 LiteLLM vLLM-primary + Bedrock Nova Lite fallback with KEDA traffic-threshold scaling, production Spot + On-Demand GPU mix, GitOps promotion (Argo CD / Flux), runbooks | Clinician sign-off on safety & quality; production SLO alerts verified |
