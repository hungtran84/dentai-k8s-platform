# FinOps & GPU Spot Optimization

Running dedicated GPU instances 24/7 for an early-stage PoC or MVP is the #1 source of avoidable cloud spend. DentAI K8s Platform applies **cloud-native FinOps patterns** so you only pay for GPU compute while it is actively serving sustained traffic, while **Bedrock Nova Lite** keeps the service available 24/7.

---

## TCO Comparison (Estimated Monthly Cost)

| Architecture | Idle GPU cost | Est. Monthly Cost | Notes |
|---|---|---|---|
| **Self-hosted vLLM, scale-to-zero on GPU Spot** | ~$0 (GPU node removed when idle) | **~$75 – $115** | `g4dn.xlarge` T4 Spot, KEDA `0 ↔ 1`, S3 weights, ECR image |
| **Amazon Bedrock On-Demand + Bedrock Knowledge Bases (OpenSearch Serverless)** | OpenSearch Serverless OCU floor is billed even when idle | **~$175 – $350** | Managed retrieval has a minimum OCU charge regardless of query volume |
| **Hybrid: vLLM primary + Bedrock Nova Lite fallback (this platform)** | **$0** Bedrock cost while idle or while vLLM serves | Self-hosted range above **+ a few cents** of fallback tokens | Bedrock On-Demand is pay-per-token: no calls = $0. Only requests answered while vLLM is at `0`, not Ready, or without a GPU node are billed |

The hybrid design keeps retrieval on **Aurora PostgreSQL Serverless v2 (`pgvector`, min 0 ACU)** instead of a Bedrock Knowledge Base, avoiding the OpenSearch Serverless OCU floor. Bedrock is used only as the LLM fallback behind LiteLLM.

!!! note "Bedrock billing"
    Bedrock On-Demand LLM inference is billed per input/output token. Provisioned Throughput (hourly) and Knowledge Bases backed by OpenSearch Serverless (OCU minimum) add baseline charges; neither is used here.

---

## Reference GPU Cost Scenarios

| Scenario | GPU Instance | Schedule | Est. GPU Cost / Month | Notes |
|---|---|---|---|---|
| **24/7 traffic-threshold scaling (current)** | 1x `g4dn.xlarge` Spot (T4 16 GB) | Wakes only at 5+ chat requests / 5 min, sleeps after 15 min idle | **~$75 – $115** (platform TCO incl. supporting services) | Bedrock fallback answers isolated questions without starting the GPU |
| **Active MVP (Business Hours)** | 1x `g6.2xlarge` Spot (L4 24 GB) | 10 hrs/day, Mon–Fri (~220 hrs/mo) | **~$90 – $110** | Spot ~60–70% cheaper than On-Demand |
| **24/7 On-Demand Single Node** | 1x `g6.2xlarge` On-Demand | 730 hrs/mo | **~$715** | Baseline without Spot or scale-to-zero |
| **Production HA (2x Multi-AZ)** | 2x `g6e.xlarge` Savings Plan | 730 hrs/mo x 2 | **~$1,900 – $2,400** | Zero cold-start, multi-AZ resilience |

!!! note "Non-GPU Baseline"
    Shared `arm64` CPU workloads (`chat-ui`, `rag-service`, `tei-embedding`, LiteLLM, Observability) run on the `apps-spot` Graviton pool.

---

## Key FinOps Levers Implemented in This Repo

1. **GPU Spot with scale-to-zero:** the dev GPU pool uses Spot; production can mix Spot + On-Demand (`manifests/01-infra-gpu/examples/`) for HA while keeping burst capacity cheap.
2. **Regional ECR image + S3 `s5cmd` weights:** `Qwen3-8B-AWQ` (5.7 GiB) downloads from private S3 in **46s** through EKS Pod Identity, with no dependency on Hugging Face at startup. The remaining bottleneck is the 9.6 GB ECR image pull/unpack (**4m46s**); total clean cold start is **~8.5 min**.
3. **Traffic-threshold scaling instead of per-request wake-up:** `manifests/02-inference-vllm/vllm-qwen3-scaledobject.yaml` uses a Prometheus trigger on `litellm_proxy_total_requests_metric_total`. Up to 4 requests in 5 minutes stay on Bedrock; more than 4 (`activationThreshold: 4`) wakes vLLM; after 15 minutes below `threshold: 5`, vLLM returns to `0`.
4. **Bedrock fallback only when needed:** LiteLLM `cooldown_time: 30` returns traffic to vLLM shortly after it is Ready. Bedrock On-Demand costs $0 when unused.
5. **Manual override:** `make scale-down` / `make scale-up`.
6. **Automatic Prefix Caching in vLLM:** Shared system prompts and RAG framing instructions are cached in KV memory across requests, lowering TTFT and compute per query.
7. **Serverless data tier:** Aurora Serverless v2 with `minCapacity: 0` pauses when idle; Valkey Serverless scales with usage.
