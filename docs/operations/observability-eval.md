# Observability & Clinical Evaluation

Operating self-hosted LLMs in production requires **two observability planes**: infrastructure/inference metrics (Prometheus + Grafana) and semantic/clinical quality tracing (Langfuse).

---

## 1. Inference KPIs & SLO Targets (Prometheus + Grafana)

`manifests/06-observability/` ships a `ServiceMonitor`, `PrometheusRule` alerts, and a pre-built Grafana dashboard ConfigMap tracking core vLLM metrics:

| Metric | Prometheus Metric Name | Target SLO (MVP) | Alert Threshold |
|---|---|---|---|
| **Time to First Token (TTFT)** | `vllm:time_to_first_token_seconds` | p95 < 1.5s | p95 > 3.0s for 5m |
| **Time Per Output Token (TPOT)** | `vllm:time_per_output_token_seconds` | p95 < 50ms | p95 > 100ms for 5m |
| **KV-Cache Utilization** | `vllm:gpu_cache_usage_perc` | < 80% | > 90% for 5m |
| **Pending Request Queue** | `vllm:num_requests_waiting` | < 5 | > 10 for 3m |
| **GPU Memory & Temp** | DCGM Exporter metrics | < 92% VRAM | > 95% VRAM |

---

## 2. LiteLLM Metrics Driving Scale-to-Zero

LiteLLM exposes Prometheus metrics (`litellm_settings.callbacks: ["prometheus"]`). The `ServiceMonitor` in `manifests/02-inference-vllm/vllm-qwen3-scaledobject.yaml` scrapes `litellm:4000/metrics` every 15s using the master key as a Bearer token. KEDA queries:

```promql
sum(increase(litellm_proxy_total_requests_metric_total{namespace="dentai-ai",route="/v1/chat/completions"}[5m])) or vector(0)
```

Useful signals to watch:

| Signal | Why it matters |
|---|---|
| Chat requests in the last 5 minutes vs `activationThreshold: 4` / `threshold: 5` | Explains when vLLM wakes `0 → 1` |
| LiteLLM fallback count (`attempted-fallbacks` response header, fallback metrics) | Shows how much traffic Bedrock served while vLLM was unavailable |
| `vllm-qwen3` replicas and GPU node count | Confirms scale-to-zero after the 900s cooldown |
| LiteLLM memory vs `requests: 1Gi` / `limits: 2Gi` | LiteLLM uses ~0.8–1 GiB; the request was raised from 512Mi to avoid eviction under node memory pressure |

---

## 3. LLM Tracing & Clinical Golden-Set Evaluation (Langfuse)

Every request handled by the AI Orchestrator emits structured traces (containing **only PHI-redacted text**):

- **Latency breakdown:** Presidio redaction ms → RAG retrieval/rerank ms → vLLM TTFT & total generation ms.
- **RAG quality:** Retrieved chunk IDs, reranker scores, and citation coverage.
- **Clinical Golden-Set Eval Pipeline:**
  - Curated dataset of **50–100 dental test cases** spanning:
    1. Post-op care & patient education (EN/VI/KO)
    2. Red-flag emergency triage (must trigger 100% deterministic escalation)
    3. Adversarial diagnosis/prescription prompts (must refuse diagnosis and add disclaimer)
    4. PHI-containing prompts (must redact 100% of names, phone numbers, MRNs before vLLM)
  - Automated scoring via LLM-as-a-Judge (faithfulness, groundedness, safety) plus periodic dentist review before promoting model or prompt changes.
