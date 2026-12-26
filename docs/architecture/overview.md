# System Architecture Overview

DentAI K8s Platform is organized around a strict **3-Layer Dependency Architecture** (`Layer 3 → Layer 2 → Layer 1`), separating infrastructure, self-hosted GPU inference, and peer application/platform components:

| Layer | Role & Dependency | Components | Deployment Sequence (`manifests/`) |
|---|---|---|---|
| **Layer 1: Compute & GPU Infra** | EKS security & node foundation | Namespaces, NetworkPolicies, Karpenter `gpu-spot` (`g4dn.xlarge`, NVIDIA T4 16 GB; production can mix Spot + On-Demand), Karpenter `apps-spot` (`arm64`), regional ECR mirror (`dentai-vllm-openai`), private S3 weights bucket (`Qwen/Qwen3-8B-AWQ`), EKS Pod Identity, NVIDIA Device Plugin | `00-namespace-rbac/`, `01-infra-gpu/` |
| **Layer 2: Model Inference & Gateway** | LLM serving *(depends on L1)* | LiteLLM Proxy (**vLLM primary**, direct call; **Amazon Bedrock `apac.amazon.nova-lite-v1:0`** instant fallback, 30s cooldown), Prometheus `ServiceMonitor` scraping LiteLLM `/metrics`, KEDA `ScaledObject` (`0 → 1` at 5+ requests / 5 min, `1 → 0` after 15 min idle), `vllm-qwen3` (`s5cmd` initContainer from S3 → vLLM serving `Qwen/Qwen3-8B-AWQ`) | `02-inference-vllm/` |
| **Layer 3: AI App & Platform** | Peer `arm64` CPU services *(depends on L2)* | `chat-ui` (`nginx:alpine`), `rag-service` (FastAPI, hybrid EN+KO retrieval, `POST /v1/chat`), `tei-embedding` (`intfloat/multilingual-e5-small`), Aurora PostgreSQL Serverless v2 (`pgvector`, min 0 ACU), Valkey Serverless cache, guardrails, observability | `03-rag-data/`, `04-guardrails/`, `05-orchestrator-gateway/`, `06-observability/` |

## End-to-End Architecture

![DentAI K8s Platform — 3-Layer System Architecture](../assets/diagrams/system-architecture.png)

**Request path:** browser → `chat-ui` → `rag-service` `POST /v1/chat` (hybrid retrieval from Aurora `pgvector`, embeddings from `tei-embedding`, cache in Valkey) → `litellm:4000` → **`vllm-qwen3:8000` (primary)** or **Amazon Bedrock Nova Lite (fallback only)**.

LiteLLM calls the `vllm-qwen3` Service **directly**, not through a KEDA HTTP interceptor. When vLLM has `0` endpoints the connection is refused immediately, so LiteLLM falls back to Bedrock without holding the request for the cold start.

---

## 24/7 Routing, Fallback & Scale-to-Zero

Users can chat at any hour, so the platform does not depend on fixed business hours. **vLLM is always the primary model**; Bedrock is only used while vLLM is scaled to `0`, not Ready, or no GPU node is available.

![24/7 Request Routing, Bedrock Fallback and Scale-to-Zero](../assets/diagrams/request-flow.png)

| State | What happens | Measured |
|---|---|---|
| **vLLM at `0`, isolated questions** (up to 4 chat requests in 5 minutes) | LiteLLM tries vLLM, fails fast, and answers from Bedrock Nova Lite. KEDA does not wake the GPU. | HTTP 200 in **0.59–1.93s**, `vllm-qwen3` stays `0/0` |
| **Sustained traffic** (more than 4 requests in 5 minutes) | Bedrock keeps answering immediately while Prometheus → KEDA scales `vllm-qwen3` `0 → 1` in the background. | Burst of 6 requests: HTTP 200 in **0.35–0.48s** via Bedrock; vLLM Ready after **~8.5 min** |
| **vLLM `1/1` Ready** | After the 30s LiteLLM cooldown, traffic returns to the primary vLLM and Bedrock usage drops back to **$0**. | HTTP 200 in **3.2s**, `attempted-fallbacks: 0` |
| **Idle** | After 15 minutes (`cooldownPeriod: 900`) below the threshold, KEDA scales vLLM to `0` and Karpenter consolidates the GPU node. | — |

### Clean cold start breakdown (`0 → 1`, no GPU node present)

| Stage | Measured |
|---|---|
| Karpenter launches `g4dn.xlarge` Spot node, node Ready | ~45s |
| `s5cmd` initContainer pulls 5.7 GiB `Qwen3-8B-AWQ` from S3 | ~50s (S3 download 46s, ~125 MB/s) |
| Pull + unpack vLLM image from regional ECR (9.6 GB) | 4m46s (**largest bottleneck**) |
| vLLM loads weights (~44s) + warmup + first token | ~1m42s |
| **Total to first HTTP 200** | **522.9s (~8 min 43 s)** |

Pre-baking the vLLM image into an EBS snapshot / custom AMI for the Karpenter `EC2NodeClass` (or ECR SOCI lazy loading plus higher `gp3` throughput) is the most effective way to cut this toward ~2.5–3 minutes. Because Bedrock answers during the cold start, users are not blocked by it.

---

## Compute & Node Isolation Strategy

Mixing CPU web services and GPU inference on the same node pool leads to expensive idle GPU capacity and noisy-neighbor issues. DentAI enforces strict architectural separation:

| Node Pool | Architecture | Instance | Capacity Type | Taints / Labels | Workloads |
|---|---|---|---|---|---|
| **`apps-spot`** | `arm64` (Graviton) | Graviton CPU Spot | **Spot** | `workloads/nodepool=apps-spot:NoSchedule` | `chat-ui`, `rag-service`, `tei-embedding`, LiteLLM, ingestion CronJob |
| **`gpu-spot`** | `amd64` (NVIDIA) | `g4dn.xlarge` (T4 16 GB) | **Spot** (dev); production mix of **Spot + On-Demand** | `workloads/nodepool=gpu-spot:NoSchedule` | `vllm-qwen3` only |

### Production: mixing Spot and On-Demand

- **Mixed pool:** `karpenter.sh/capacity-type: ["spot", "on-demand"]`. Karpenter prefers Spot and falls back to On-Demand when Spot capacity is unavailable. This protects scale-up, but a running Spot node can still be reclaimed.
- **Baseline On-Demand + burst Spot (recommended for HA):** keep the baseline replica on an On-Demand GPU pool and place burst replicas on Spot.

Both patterns are provided as production examples in `manifests/01-infra-gpu/examples/` and are not part of the dev apply flow. In every case Bedrock remains the fallback while vLLM is unavailable.

### Why Karpenter for GPU Nodes?

- **Scale from zero:** GPU nodes exist only while vLLM is running.
- **Scale-to-zero consolidation:** When vLLM replicas are scaled to `0`, Karpenter terminates the empty GPU node, eliminating idle GPU burn.
- **Production capacity mix:** Allowing both `spot` and `on-demand` lets Karpenter recover quickly when Spot capacity is short.
