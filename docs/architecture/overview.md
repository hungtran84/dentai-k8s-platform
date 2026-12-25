# System Architecture Overview

DentAI K8s Platform is structured into **seven cleanly separated Kubernetes layers**, enabling independent scaling, strict network boundaries, and incremental on-demand deployment.

## End-to-End Architecture

![DentAI K8s Platform — System Architecture](../assets/diagrams/system-architecture.png)

---

## Request Lifecycle (SSE Streaming Flow)

![SSE Request Lifecycle & Clinical Safety Pipeline](../assets/diagrams/request-flow.png)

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
