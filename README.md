# DentAI K8s Platform

[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-526CFE?logo=materialformkdocs&logoColor=white)](https://hungtran84.github.io/dentai-k8s-platform/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-1.31%2B-326CE5?logo=kubernetes&logoColor=white)](manifests/)
[![vLLM](https://img.shields.io/badge/Inference-vLLM-orange)](manifests/02-inference-vllm/)

Production-grade **Dental & Healthcare GenAI MVP** running self-hosted open-weight medical LLMs (**MedGemma 2**, **Qwen3**) on **Kubernetes (EKS)** with **vLLM** as the primary model, **Amazon Bedrock Nova Lite** as an instant fallback, **Karpenter GPU Spot scale-to-zero**, **pgvector Hybrid RAG**, **Microsoft Presidio PHI/PII redaction**, and **clinical safety guardrails**.

> **Documentation site:** [https://hungtran84.github.io/dentai-k8s-platform/](https://hungtran84.github.io/dentai-k8s-platform/)

---

## Architecture Overview

![DentAI K8s Platform — System Architecture](docs/assets/diagrams/system-architecture.png)

---

## Key Highlights

- **Self-Hosted Medical & Multilingual LLMs:** OpenAI-compatible inference powered by **vLLM** with PagedAttention and Automatic Prefix Caching. Supports **MedGemma 2 E4B** (single NVIDIA L4 24 GB), **MedGemma 2 26B MoE** (4-bit on L40S 48 GB), and **Qwen3-30B-A3B** (AWQ multilingual).
- **24/7 Availability without Idle GPU Cost:** **vLLM (`Qwen3-8B-AWQ`) is always the primary**. When vLLM is scaled to `0`, not Ready, or no GPU node is available, **LiteLLM** falls back instantly to **Amazon Bedrock Nova Lite** (`apac.amazon.nova-lite-v1:0`, measured **0.35–1.93s**). A KEDA **Prometheus** `ScaledObject` reads LiteLLM request counts and wakes vLLM `0 → 1` only when traffic reaches **5+ requests in 5 minutes**, then scales it back to `0` after **15 minutes** idle. Isolated questions never start a GPU.
- **Regional Image & Weight Staging:** The vLLM image is mirrored to a regional **ECR** repository, and `Qwen3-8B-AWQ` weights (5.7 GiB) are pre-staged in a private same-region **S3** bucket and pulled by an `s5cmd` initContainer through **EKS Pod Identity**. Measured clean cold start on a fresh `g4dn.xlarge` Spot node: **~8.5 minutes** (node ~45s, S3 weights 46s, ECR pull/unpack 4m46s, vLLM load + warmup ~1m42s). Users do not wait for it because Bedrock answers meanwhile.
- **Privacy & Clinical Safety by Design:** Every prompt passes through **Microsoft Presidio** for PHI/PII redaction before reaching the LLM, paired with deterministic red-flag dental symptom escalation (e.g., facial swelling, airway compromise, uncontrolled bleeding) and mandatory citation + non-diagnosis disclaimers.
- **3-Layer Dependency Architecture & On-Demand Deployment:** Structured into **3 real dependency layers** (**Layer 1: Compute & GPU Infra** ← **Layer 2: Model Inference** ← **Layer 3: AI App & Platform**), with `manifests/00..06` organized as a clean on-demand `Makefile` / `kubectl` / `helm` deployment sequence.

---

## Repository Structure (3-Layer Architecture)

The platform follows a strict **3-layer dependency model** (`Layer 3 → Layer 2 → Layer 1`), while `manifests/00..06` provide the ordered on-demand deployment sequence:

| Architecture Layer | Deploy Step (`manifests/`) | Component | Purpose |
|---|---|---|---|
| **Layer 1: Compute & GPU Infra** | `00-namespace-rbac/` | Namespaces, RBAC, NetworkPolicies | Isolation & IRSA foundation between CPU app and GPU inference planes |
| **Layer 1: Compute & GPU Infra** | `01-infra-gpu/` | Karpenter EC2NodeClass & Spot NodePools (`gpu-spot`, `apps-spot`), NVIDIA Device Plugin, prod Spot + On-Demand examples | On-demand `amd64` NVIDIA GPU provisioning (`g4dn.xlarge` T4 in dev) and `arm64` CPU Spot, with taints |
| **Layer 2: Model Inference** | `02-inference-vllm/` | vLLM (MedGemma 2 / Qwen3), LiteLLM gateway, Bedrock fallback, KEDA Prometheus scaler | vLLM primary + Bedrock Nova Lite fallback, ECR image, S3 `s5cmd` weight loader, traffic-threshold scale-to-zero (depends on L1) |
| **Layer 3: AI App & Platform** | `03-rag-data/` | pgvector schema/init, BGE-M3, Reranker, Valkey | Hybrid vector + full-text dental knowledge retrieval & caching |
| **Layer 3: AI App & Platform** | `03-rag-data/rag/` | RAG service, ACK Aurora PostgreSQL Serverless v2 (`pgvector`), ACK ElastiCache Serverless for Valkey, ingestion CronJob on `apps-spot` | Standalone retrieval API (`POST /v1/retrieve`) serving cited chunks to any LLM |
| **Layer 3: AI App & Platform** | `04-guardrails/` | Presidio Analyzer/Anonymizer, Clinical Safety Rules | PHI/PII masking and deterministic red-flag clinical safety enforcement |
| **Layer 3: AI App & Platform** | `05-orchestrator-gateway/` | `chat-ui` (`nginx:alpine`), FastAPI AI Orchestrator, SSE Ingress | Chat UI proxying to `rag-service` `/v1/chat`, streaming orchestration with HPA (calls L2 for inference) |
| **Layer 3: AI App & Platform** | `06-observability/` | ServiceMonitor, PrometheusRule, Grafana CM, Langfuse | TTFT/TPOT/KV-cache dashboards, SLO alerts, and LLM tracing |
| **App & Tooling** | `services/ai-orchestrator/` | Minimal FastAPI MVP service | Runnable SSE streaming orchestrator with Presidio + vLLM hooks |
| **App & Tooling** | `services/rag-service/` | FastAPI RAG service | Hybrid retrieval (pgvector HNSW + `tsvector` RRF + rerank), Help Center / Markdown ingestion, local Docker Compose stack |
| **App & Tooling** | `scripts/` | `sync-weights-to-s3.sh`, `smoke-test.sh` | Model weight mirroring and end-to-end SSE smoke tests |
| **Documentation** | `docs/` & `mkdocs.yml` | MkDocs Material site | Architecture, security, FinOps, and deployment documentation |

| Path | Contents | Description |
|---|---|---|
| `manifests/00-namespace-rbac/` | Namespaces, RBAC, NetworkPolicies | Strict isolation between CPU app workloads and GPU inference pods |
| `manifests/01-infra-gpu/` | Karpenter EC2NodeClass & NodePool, NVIDIA Device Plugin | On-demand `amd64` NVIDIA GPU Spot provisioning with taints |
| `manifests/02-inference-vllm/` | vLLM (MedGemma 2 / Qwen3), LiteLLM, KEDA | Self-hosted inference, S3 `s5cmd` weight loader, scale-to-zero |
| `manifests/03-rag-data/` | pgvector schema/init, BGE-M3, Reranker, Valkey | Hybrid vector + full-text dental knowledge retrieval & caching |
| `manifests/03-rag-data/rag/` | RAG service + ACK serverless Aurora `pgvector` & Valkey on `apps-spot` | Retrieval API, nightly incremental ingestion, scale-to-zero storage |
| `manifests/04-guardrails/` | Presidio Analyzer/Anonymizer, Clinical Safety Rules | PHI/PII masking and red-flag clinical safety enforcement |
| `manifests/05-orchestrator-gateway/` | FastAPI AI Orchestrator, SSE Ingress / VirtualService | End-to-end streaming orchestration with HPA |
| `manifests/06-observability/` | ServiceMonitor, PrometheusRule, Grafana CM, Langfuse | TTFT/TPOT/KV-cache dashboards, alerts, and LLM tracing |
| `services/ai-orchestrator/` | Minimal FastAPI MVP service | Runnable SSE streaming orchestrator with Presidio + vLLM hooks |
| `services/rag-service/` | FastAPI RAG service | Hybrid retrieval (pgvector HNSW + `tsvector` RRF + rerank), Help Center / Markdown ingestion, local Docker Compose stack |
| `scripts/` | `sync-weights-to-s3.sh`, `smoke-test.sh` | Model weight mirroring and end-to-end SSE smoke tests |
| `docs/` & `mkdocs.yml` | MkDocs Material site | Full architecture, security, FinOps, and deployment documentation |

---

## Quickstart (On-Demand Deploy)

### Prerequisites
- Kubernetes `1.31+` cluster (EKS recommended) with Karpenter `v1+`, Helm `v3.14+`, and `kubectl`
- Existing PostgreSQL instance with `pgvector` extension enabled (or deploy a dev Postgres pod)
- S3 bucket with pre-staged model weights (see `scripts/sync-weights-to-s3.sh`)

### On-Demand Deployment Sequence (L1 → L2 → L3)

```bash
# Layer 1: Compute & GPU Infra (Namespaces/RBAC + Karpenter GPU Spot)
make deploy-namespaces
make deploy-infra-gpu

# Layer 2: Model Inference (vLLM MedGemma 2 E4B + LiteLLM)
make deploy-inference MODEL=medgemma-e4b

# Layer 3: AI App & Platform (peer components on arm64 CPU)
make deploy-rag
make deploy-apps-spot      # Karpenter apps-spot CPU pool for the RAG service
make deploy-rag-service   # RAG service + ACK serverless Aurora pgvector & Valkey
make deploy-guardrails
make deploy-orchestrator
make deploy-observability
```

### FinOps Controls (Save GPU Costs When Idle)

```bash
# Scale GPU workloads to 0 — Karpenter terminates the Spot GPU node automatically
make scale-down

# Scale back to 1 when ready to test (~8.5 min clean cold start on a fresh GPU node)
make scale-up
# With the 24/7 profile you do not need this: KEDA wakes vLLM on sustained traffic
# and Bedrock Nova Lite answers while vLLM starts.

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
