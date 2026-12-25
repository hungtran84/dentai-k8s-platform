# System Architecture Overview

DentAI K8s Platform is structured into **seven cleanly separated Kubernetes layers**, enabling independent scaling, strict network boundaries, and incremental on-demand deployment.

## End-to-End Architecture

```mermaid
flowchart TB
    Client["Mobile / Web Client<br/>(HTTPS + SSE Stream)"] --> Ingress["Layer 05 · API Gateway / Ingress<br/>(TLS, JWT Auth, Rate Limit, SSE Buffering Off)"]
    Ingress --> Orch["Layer 05 · AI Orchestrator<br/>(FastAPI · arm64 CPU · HPA)"]

    subgraph L04["Layer 04 · Privacy & Clinical Guardrails (dentai-ai)"]
        Presidio["Microsoft Presidio<br/>Analyzer + Anonymizer"]
        ClinicalRules["Clinical Policy Engine<br/>(Red-Flag & Non-Diagnosis)"]
    end

    subgraph L03["Layer 03 · Hybrid RAG & Memory (dentai-ai)"]
        Valkey[("Valkey<br/>Session & Semantic Cache")]
        Embed["BGE-M3<br/>Embeddings"]
        PG[("PostgreSQL + pgvector<br/>HNSW + Full-Text BM25")]
        Rerank["BGE-Reranker-v2-M3"]
    end

    subgraph L02["Layer 02 · Inference Plane (dentai-gpu · amd64 Spot)"]
        LiteLLM["LiteLLM Proxy<br/>(Model Routing + Bedrock Fallback)"]
        vLLM["vLLM Engine<br/>(MedGemma 2 / Qwen3)"]
        S3[("S3 Model Weights<br/>(s5cmd initContainer)")]
    end

    subgraph L06["Layer 06 · Observability & Eval (dentai-obs)"]
        Prom["Prometheus + Grafana<br/>(TTFT, TPOT, KV-Cache)"]
        Langfuse["Langfuse<br/>(Traces, Scores, Prompt Versions)"]
    end

    Orch --> Presidio
    Orch --> ClinicalRules
    Orch --> Valkey
    Orch --> Embed --> PG --> Rerank --> Orch
    Orch --> LiteLLM --> vLLM
    S3 -. fast pull .-> vLLM
    vLLM -. /metrics .-> Prom
    Orch -. OTel / SDK .-> Langfuse
```

---

## Request Lifecycle (SSE Streaming Flow)

```mermaid
sequenceDiagram
    autonumber
    participant U as Mobile/Web Client
    participant G as API Gateway (SSE)
    participant O as AI Orchestrator
    participant P as Presidio (PHI/PII)
    participant R as Hybrid RAG (pgvector)
    participant L as LiteLLM -> vLLM (GPU)

    U->>G: POST /v1/chat/stream (Bearer JWT)
    G->>O: Forward request (buffering disabled)
    O->>P: Analyze & anonymize user prompt
    P-->>O: Masked prompt + entity map
    O->>O: Deterministic red-flag symptom check
    alt Red-flag dental emergency detected
        O-->>U: Immediate SSE emergency escalation + disclaimer
    else Safe informational / clinical workflow query
        O->>R: Hybrid search (BGE-M3 vector + BM25) -> Rerank top-k
        R-->>O: Grounded dental knowledge chunks + citations
        O->>L: OpenAI-compatible streaming chat completion
        loop Token stream
            L-->>O: Token delta
            O-->>U: SSE event: token
        end
        O-->>U: SSE event: citations & clinical disclaimer
    end
```

---

## Compute & Node Isolation Strategy

Mixing CPU web services and GPU inference on the same node pool leads to expensive idle GPU capacity and noisy-neighbor issues. DentAI enforces strict architectural separation:

| Node Pool | Architecture | Instance Examples | Capacity Type | Taints / Labels | Workloads |
|---|---|---|---|---|---|
| **App / Data Pool** | `arm64` (Graviton) | `m7g.large`, `c7g.large` | On-Demand / Spot | `workload-type=ai-app` | AI Orchestrator, Presidio, LiteLLM, Valkey, Langfuse |
| **GPU Inference Pool** | `amd64` (NVIDIA) | `g6.2xlarge` (L4), `g6e.xlarge` (L40S), `g5.2xlarge` (A10G) | **Spot** (PoC/MVP) or On-Demand (Prod HA) | `nvidia.com/gpu=true:NoSchedule`, `workload-type=gpu-inference` | vLLM inference pods only |

### Why Bottlerocket + Karpenter for GPU Nodes?

- **Minimal OS surface:** Bottlerocket NVIDIA AMIs include pre-baked NVIDIA drivers and container runtime support without managing host OS packages.
- **Fast Spot diversification:** Karpenter's `NodePool` declares multiple GPU families (`g6.2xlarge`, `g6.xlarge`, `g5.2xlarge`) across AZs so Spot interruptions recover rapidly on whichever capacity pool is available.
- **Scale-to-zero consolidation:** When vLLM replicas are scaled to `0`, Karpenter terminates the GPU node after `consolidateAfter: 5m`, eliminating idle GPU burn.
