# Layer 02 — Self-Hosted Inference Plane (vLLM + LiteLLM + KEDA)

Provides three interchangeable vLLM deployment manifests:
- `vllm-medgemma-e4b.yaml` (default, 1x L4 24GB Spot, `replicas: 1`)
- `vllm-medgemma-26b-moe.yaml` (1x L40S 48GB Spot, 4-bit AWQ, `replicas: 0` by default)
- `vllm-qwen3-30b.yaml` (multilingual AWQ 4-bit, `replicas: 0` by default)

All variants pull pre-staged model weights from S3 using an `s5cmd` initContainer. The T4 profile pulls the vLLM image from a regional ECR mirror and weights from private S3 through EKS Pod Identity; the measured clean cold start is ~8.5 minutes, dominated by the 9.6 GB image pull/unpack (4m46s).

## T4 profile — Qwen3-8B-AWQ + LiteLLM gateway (vLLM primary, Bedrock fallback) + KEDA traffic-threshold scaling

For a single NVIDIA T4 16GB node (`gpu-spot`, amd64) serving RAG Q&A 24/7, with users able to chat at any time:

- `vllm-qwen3-8b-awq.yaml` — `vllm/vllm-openai:v0.19.1` serving `Qwen/Qwen3-8B-AWQ` with `--quantization awq --dtype half` (T4 has no BF16/FP8), `replicas: 0` (owned by KEDA).
- `litellm-gateway.yaml` — LiteLLM proxy (`ghcr.io/berriai/litellm:main-stable`, arm64/amd64) on `apps-spot`, memory `requests: 1Gi` / `limits: 2Gi` (steady usage is ~0.8–1 GiB; a 512Mi request made it an eviction candidate under node memory pressure), ServiceAccount `litellm` bound to a Bedrock-invoke IAM role through EKS Pod Identity.
  - **Primary** `dentai-qwen3-8b` → `http://vllm-qwen3.dentai-ai.svc.cluster.local:8000/v1` directly. When vLLM has 0 endpoints the connection is refused immediately, so there is no cold-start wait.
  - **Fallback only** `dentai-bedrock-fallback` → `bedrock/apac.amazon.nova-lite-v1:0` (On-Demand, pay per token, $0 when unused). `additional_drop_params: ["chat_template_kwargs"]` strips the Qwen-only field that Bedrock rejects.
  - `router_settings`: `fallbacks: [{"dentai-qwen3-8b": ["dentai-bedrock-fallback"]}]`, `num_retries: 0`, `allowed_fails: 1`, `cooldown_time: 30`. After the 30s cooldown LiteLLM tries the primary again, so traffic returns to vLLM shortly after it becomes Ready.
  - `litellm_settings.callbacks: ["prometheus"]` exposes `/metrics` (Bearer master key required). `general_settings.disable_model_info_refresh: true` is kept.
- `vllm-qwen3-scaledobject.yaml` — `ServiceMonitor` scraping `litellm:4000/metrics` every 15s, plus a KEDA `ScaledObject` (`minReplicaCount: 0`, `maxReplicaCount: 1`, `pollingInterval: 15`, `cooldownPeriod: 900`) with a Prometheus trigger:
  `sum(increase(litellm_proxy_total_requests_metric_total{namespace="dentai-ai",route="/v1/chat/completions"}[5m])) or vector(0)`, `activationThreshold: "4"`, `threshold: "5"`.
  This replaces the former KEDA `HTTPScaledObject`; the KEDA HTTP add-on is no longer in the request path (`keda-add-ons-http-values.yaml` is kept for reference only).

Request path: client → `rag-service` → `litellm:4000` → `vllm-qwen3:8000` (primary) or Amazon Bedrock Nova Lite (fallback while vLLM is at 0 / not Ready / no GPU Spot node).

Scaling behaviour:
- Isolated off-hours questions (up to 4 chat requests in 5 minutes) are answered by Bedrock in about 1–2s and do **not** wake the GPU.
- Sustained traffic (more than 4 requests in 5 minutes) makes KEDA scale `vllm-qwen3` 0 → 1 in the background while Bedrock keeps answering.
- Once vLLM is Ready and the LiteLLM cooldown has passed, every following request goes to vLLM again.
- After 15 minutes (`cooldownPeriod: 900`) below the threshold, KEDA scales vLLM back to 0.

With regional ECR image mirroring + same-region S3 weight pre-staging via `s5cmd` initContainer + EKS Pod Identity, `Qwen/Qwen3-8B-AWQ` (5.7 GiB) downloads in ~46s and loads in ~44s; image pull/unpack (~9.6 GB compressed on 4-vCPU `g4dn.xlarge`) remains ~4.8 min, bringing total cold start to ~8.5 min (522.9s measured) (or ~2–3 min with a pre-baked AMI / EBS snapshot). Users do not wait for this cold start because Bedrock answers meanwhile.
