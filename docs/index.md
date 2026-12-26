# DentAI K8s Platform

Welcome to **DentAI K8s Platform** — a production-grade, self-hosted **Dental & Healthcare GenAI MVP** built on Kubernetes.

This platform demonstrates how an SRE / Platform Engineering team can serve domain-specific open-weight medical LLMs (**MedGemma 2**, **Qwen3**) on AWS EKS using **vLLM** as the primary model, **Amazon Bedrock Nova Lite** as a fallback, **Karpenter GPU Spot**, **Hybrid RAG (pgvector)**, **Microsoft Presidio PHI/PII redaction**, and **clinical safety guardrails** — while keeping idle GPU spend near zero and staying available 24/7.

---

## MVP Scope & Use Cases

| Persona | Use Case | Safety Boundary |
|---|---|---|
| **Dental Clinician** | Post-op instruction drafting, material & CAD/CAM workflow lookup, clinical terminology explanation, multilingual patient handouts | Citation-backed answers grounded in curated dental knowledge; clinician remains final decision-maker |
| **Patient (Mobile / Web)** | Pre-visit preparation, post-extraction/implant care education, oral hygiene Q&A, clinic FAQ | **Strict non-diagnosis**: never diagnoses, never prescribes dosages, escalates red-flag symptoms immediately |

!!! warning "Clinical Safety Principle"
    This platform is an **informational & workflow assistant**, not a Software as a Medical Device (SaMD). All patient-facing outputs enforce deterministic red-flag escalation, source citations, and explicit non-diagnosis disclaimers.

---

## Architectural Pillars

1. **Compute Isolation (`arm64` CPU vs `amd64` GPU Spot):** Application services, RAG, guardrails, and observability run on cost-effective `arm64` (Graviton) nodes; only vLLM inference pods schedule onto tainted `amd64` NVIDIA GPU Spot nodes managed by Karpenter.
2. **Self-Hosted Primary Inference with Managed Fallback:** OpenAI-compatible vLLM endpoints with PagedAttention and Automatic Prefix Caching. The vLLM image comes from a regional ECR mirror and weights from private S3 via `s5cmd` + EKS Pod Identity. **LiteLLM keeps vLLM primary** and falls back to **Bedrock Nova Lite** only while vLLM is scaled to `0`, not Ready, or no GPU node is available; KEDA scales vLLM from LiteLLM request metrics.
3. **Hybrid RAG + Semantic Caching:** Aurora PostgreSQL Serverless v2 (`pgvector` HNSW + `tsvector`) with hybrid English + Korean retrieval, `multilingual-e5-small` embeddings served by TEI, and Valkey Serverless caching. `chat-ui` calls `rag-service` `POST /v1/chat`, which retrieves context and generates the answer through LiteLLM.
4. **Defense-in-Depth Privacy & Guardrails:** Microsoft Presidio masks PHI/PII before LLM inference; policy guardrails detect red-flag dental emergencies before and after generation.
5. **3-Layer Dependency Model & On-Demand Deployment:** Clean separation into **Layer 1 (Compute & GPU Infra)**, **Layer 2 (Model Inference)**, and **Layer 3 (AI App & Platform)**, deployed on demand via `manifests/00..06`, `make`, `kubectl`, and `helm`.

---

## Quick Navigation

- [System Overview](architecture/overview.md) — End-to-end architecture, 24/7 routing and fallback flow, and node isolation
- [Model Selection](architecture/model-selection.md) — Open-weight medical & multilingual model comparison
- [Security & Compliance](architecture/security-compliance.md) — HIPAA/GDPR controls, PHI redaction, and clinical safety
- [RAG Service](components/rag-service.md) — Layer 3 retrieval API, ingestion pipeline, hybrid search, and serverless storage on `apps-spot`
- [On-Demand Deployment Guide](deployment/on-demand-guide.md) — Step-by-step `kubectl` & `helm` rollout
- [FinOps & GPU Spot](operations/cost-finops.md) — Cost breakdown and scale-to-zero strategy
- [Observability & Evals](operations/observability-eval.md) — vLLM KPIs, Langfuse tracing, and clinical golden-set evals
