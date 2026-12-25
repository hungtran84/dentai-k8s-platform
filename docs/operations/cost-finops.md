# FinOps & GPU Spot Optimization

Running dedicated GPU instances 24/7 for an early-stage PoC or MVP is the #1 source of avoidable cloud spend. DentAI K8s Platform applies **cloud-native FinOps patterns** so you only pay for GPU compute while actively testing or serving traffic.

---

## Monthly Cost Comparison (Estimated AWS Pricing)

| Scenario | GPU Instance | Schedule | Est. GPU Cost / Month | Notes |
|---|---|---|---|---|
| **PoC / Occasional Testing (Recommended)** | 1x `g6.2xlarge` Spot (L4 24 GB) | ~1–2 hrs/day via `scale-up` / `scale-down` or KEDA | **~$15 – $35** | Karpenter terminates GPU node when idle |
| **Active MVP (Business Hours)** | 1x `g6.2xlarge` Spot (L4 24 GB) | 10 hrs/day, Mon–Fri (~220 hrs/mo) | **~$90 – $110** | Spot ~60–70% cheaper than On-Demand |
| **Higher-Accuracy Clinical MVP** | 1x `g6e.xlarge` Spot (L40S 48 GB) | ~2 hrs/day (~60 hrs/mo) | **~$45 – $65** | Runs MedGemma 2 26B MoE (4-bit) |
| **24/7 On-Demand Single Node** | 1x `g6.2xlarge` On-Demand | 730 hrs/mo | **~$715** | Baseline without Spot or scale-to-zero |
| **Production HA (2x Multi-AZ)** | 2x `g6e.xlarge` Savings Plan | 730 hrs/mo x 2 | **~$1,900 – $2,400** | Zero cold-start, multi-AZ resilience |

!!! note "Non-GPU Baseline"
    Shared `arm64` CPU workloads (Orchestrator, Presidio, BGE-M3, Valkey, Observability) fit on existing cluster capacity or 2 small Graviton nodes (~$60–$90/mo).

---

## Four Key FinOps Levers Implemented in This Repo

1. **Multi-Instance Spot Diversification:** `manifests/01-infra-gpu/karpenter-nodepool-gpu-spot.yaml` allows `g6.2xlarge`, `g6.xlarge`, and `g5.2xlarge` across availability zones to minimize Spot capacity-not-available errors.
2. **S3 + `s5cmd` Fast Cold Starts:** Pre-staged weights in same-region S3 stream at multi-Gbps over VPC Gateway Endpoint, cutting cold-start time from ~12 minutes (HF Hub) down to **2–3 minutes**.
3. **Manual & Automated Scale-to-Zero:**
   - Manual CLI: `make scale-down` / `make scale-up`
   - Automated: `manifests/02-inference-vllm/keda-scale-to-zero.yaml` scales vLLM to `0` after 15 minutes of zero active requests.
4. **Automatic Prefix Caching in vLLM:** Shared dental system prompts and RAG framing instructions are cached in KV memory across requests, lowering TTFT and compute per query.
