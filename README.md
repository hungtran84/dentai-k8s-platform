# DentAI K8s Platform

[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-526CFE?logo=materialformkdocs&logoColor=white)](https://hungtran84.github.io/dentai-k8s-platform/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-1.31%2B-326CE5?logo=kubernetes&logoColor=white)](manifests/)
[![vLLM](https://img.shields.io/badge/Inference-vLLM-orange)](manifests/02-inference-vllm/)

Production-grade **Dental & Healthcare GenAI MVP** running self-hosted open-weight medical LLMs (**MedGemma 2**, **Qwen3**) on **Kubernetes (EKS)** with **vLLM**, **Karpenter GPU Spot scale-to-zero**, **pgvector Hybrid RAG**, **Microsoft Presidio PHI/PII redaction**, and **clinical safety guardrails**.

> **Documentation site:** [https://hungtran84.github.io/dentai-k8s-platform/](https://hungtran84.github.io/dentai-k8s-platform/)

---

## Architecture Overview

```mermaid
flowchart LR
    Mobile["Mobile / Web Client<br/>(SSE Streaming)"] --> GW["API Gateway / Ingress<br/>(TLS + Rate Limit + SSE)"]
    GW --> Orch["AI Orchestrator<br/>(FastAPI · arm64 CPU)"]

    subgraph Guardrails["Layer 04 · Privacy & Clinical Guardrails"]
        Presidio["Presidio Analyzer<br/>& Anonymizer (PHI/PII)"]
        Policy["Clinical Safety Policy<br/>(Red-Flag & Non-Diagnosis)"]
    end

    subgraph RAG["Layer 03 · Hybrid RAG & Memory"]
        Embed["BGE-M3 Embeddings"]
        Rerank["BGE-Reranker-v2-M3"]
        PG[("PostgreSQL + pgvector<br/>(HNSW + BM25)")]
        Valkey[("Valkey<br/>(Session & Semantic Cache)")]
    end

    subgraph Inference["Layer 02 · Self-Hosted Inference (GPU Spot)"]
        LiteLLM["LiteLLM Proxy<br/>(Routing + Fallback)"]
        vLLM["vLLM Serving<br/>(MedGemma 2 E4B / 26B MoE<br/>or Qwen3-30B-A3B)"]
        S3[("S3 Model Cache<br/>(s5cmd fast cold-start)")]
    end

    subgraph Obs["Layer 06 · Observability & Eval"]
        Prom["Prometheus + Grafana<br/>(TTFT / TPOT / KV-Cache)"]
        Langfuse["Langfuse<br/>(LLM Tracing & Evals)"]
    end

    Orch --> Presidio
    Orch --> Policy
    Orch --> Embed --> PG
    PG --> Rerank --> Orch
    Orch --> Valkey
    Orch --> LiteLLM --> vLLM
    S3 -. initContainer .-> vLLM
    vLLM -. metrics .-> Prom
    Orch -. traces .-> Langfuse
```

---

## Key Highlights

- **Self-Hosted Medical & Multilingual LLMs:** OpenAI-compatible inference powered by **vLLM** with PagedAttention and Automatic Prefix Caching. Supports **MedGemma 2 E4B** (single NVIDIA L4 24 GB), **MedGemma 2 26B MoE** (4-bit on L40S 48 GB), and **Qwen3-30B-A3B** (AWQ multilingual).
- **FinOps-First GPU Spot & Scale-to-Zero:** Karpenter provisions `amd64` Bottlerocket GPU Spot nodes (`g6.2xlarge`, `g6.xlarge`, `g5.2xlarge`) on demand and consolidates them within minutes when idle. Pre-staging weights on S3 with `s5cmd` keeps cold starts to **2–3 minutes**, bringing occasional PoC/MVP GPU costs down to **~$15–$35/month**.
- **Privacy & Clinical Safety by Design:** Every prompt passes through **Microsoft Presidio** for PHI/PII redaction before reaching the LLM, paired with deterministic red-flag dental symptom escalation (e.g., facial swelling, airway compromise, uncontrolled bleeding) and mandatory citation + non-diagnosis disclaimers.
- **On-Demand Layered Deployment:** Every architectural layer lives in its own folder under `manifests/` and deploys cleanly via `Makefile`, `kubectl`, and `helm`.

---

## Repository Structure

| Layer / Path | Component | Purpose |
|---|---|---|
| `manifests/00-namespace-rbac/` | Namespaces, RBAC, NetworkPolicies | Strict isolation between CPU app workloads and GPU inference pods |
| `manifests/01-infra-gpu/` | Karpenter EC2NodeClass & NodePool, NVIDIA Device Plugin | On-demand `amd64` NVIDIA GPU Spot provisioning with taints |
| `manifests/02-inference-vllm/` | vLLM (MedGemma 2 / Qwen3), LiteLLM, KEDA | Self-hosted inference, S3 `s5cmd` weight loader, scale-to-zero |
| `manifests/03-rag-data/` | pgvector schema/init, BGE-M3, Reranker, Valkey | Hybrid vector + full-text dental knowledge retrieval & caching |
| `manifests/04-guardrails/` | Presidio Analyzer/Anonymizer, Clinical Safety Rules | PHI/PII masking and red-flag clinical safety enforcement |
| `manifests/05-orchestrator-gateway/` | FastAPI AI Orchestrator, SSE Ingress / VirtualService | End-to-end streaming orchestration with HPA |
| `manifests/06-observability/` | ServiceMonitor, PrometheusRule, Grafana CM, Langfuse | TTFT/TPOT/KV-cache dashboards, alerts, and LLM tracing |
| `services/ai-orchestrator/` | Minimal FastAPI MVP service | Runnable SSE streaming orchestrator with Presidio + vLLM hooks |
| `scripts/` | `sync-weights-to-s3.sh`, `smoke-test.sh` | Model weight mirroring and end-to-end SSE smoke tests |
| `docs/` & `mkdocs.yml` | MkDocs Material site | Full architecture, security, FinOps, and deployment documentation |

---

## Quickstart (On-Demand Deploy)

### Prerequisites
- Kubernetes `1.31+` cluster (EKS recommended) with Karpenter `v1+`, Helm `v3.14+`, and `kubectl`
- Existing PostgreSQL instance with `pgvector` extension enabled (or deploy a dev Postgres pod)
- S3 bucket with pre-staged model weights (see `scripts/sync-weights-to-s3.sh`)

### Deploy Layer by Layer

```bash
# 1. Namespaces, ServiceAccounts, and NetworkPolicies
make deploy-namespaces

# 2. GPU infrastructure (Karpenter Spot NodePool + NVIDIA Device Plugin)
make deploy-infra-gpu

# 3. Inference layer (vLLM MedGemma 2 E4B + LiteLLM)
make deploy-inference MODEL=medgemma-e4b

# 4. Hybrid RAG layer (pgvector schema, BGE-M3, Reranker, Valkey)
make deploy-rag

# 5. Privacy & Clinical Guardrails (Presidio + Clinical Policy)
make deploy-guardrails

# 6. AI Orchestrator & SSE Gateway
make deploy-orchestrator

# 7. Observability (Prometheus ServiceMonitor, Alerts, Grafana Dashboard, Langfuse)
make deploy-observability
```

### FinOps Controls (Save GPU Costs When Idle)

```bash
# Scale GPU workloads to 0 — Karpenter terminates the Spot GPU node automatically
make scale-down

# Scale back to 1 when ready to test (ready in ~2–3 min via S3 s5cmd cache)
make scale-up

# Check cluster status across all layers
make status
```

### Local Documentation Preview

```bash
pip install mkdocs-material
make docs-serve
```

---

## License

MIT License — see [LICENSE](LICENSE).
