# Layer 02 — Self-Hosted Inference Plane (vLLM + LiteLLM + KEDA)

Provides three interchangeable vLLM deployment manifests:
- `vllm-medgemma-e4b.yaml` (default, 1x L4 24GB Spot, `replicas: 1`)
- `vllm-medgemma-26b-moe.yaml` (1x L40S 48GB Spot, 4-bit AWQ, `replicas: 0` by default)
- `vllm-qwen3-30b.yaml` (multilingual AWQ 4-bit, `replicas: 0` by default)

All variants pull pre-staged model weights from S3 using an `s5cmd` initContainer for 2–3 minute cold starts.

## T4 profile — Qwen3-8B-AWQ + LiteLLM gateway + KEDA HTTP scale-to-zero

For a single NVIDIA T4 16GB node (`gpu-spot`, amd64) serving RAG Q&A:

- `vllm-qwen3-8b-awq.yaml` — `vllm/vllm-openai:v0.19.1` serving `Qwen/Qwen3-8B-AWQ` with `--quantization awq --dtype half` (T4 has no BF16/FP8), `replicas: 0` (owned by KEDA).
- `keda-add-ons-http-values.yaml` — Helm values for the KEDA HTTP add-on (chart 0.12.2), installed next to KEDA in namespace `keda`.
- `vllm-qwen3-httpscaledobject.yaml` — `HTTPScaledObject` routing by Host header (`vllm-qwen3.dentai-ai...`), `min: 0`, `max: 1`, `scaledownPeriod: 900`.
- `litellm-gateway.yaml` — LiteLLM proxy (`ghcr.io/berriai/litellm:main-stable`, arm64/amd64) on `apps-spot`. Model `dentai-qwen3-8b` is forwarded to the interceptor proxy with `Host: vllm-qwen3.dentai-ai.svc.cluster.local`, so gateway requests wake vLLM from zero.

Request path: client → `litellm:4000` → `keda-add-ons-http-interceptor-proxy.keda:8080` → `vllm-qwen3:8000`.

With regional ECR image mirroring + same-region S3 weight pre-staging via `s5cmd` initContainer + EKS Pod Identity, `Qwen/Qwen3-8B-AWQ` (5.7 GiB) downloads in ~46s and loads in ~44s; image pull/unpack (~9.6 GB compressed on 4-vCPU `g4dn.xlarge`) remains ~4.8 min, bringing total cold start to ~7.5–8 min (or ~2–3 min with a pre-baked AMI / EBS snapshot). Interceptor/gateway timeouts stay at 900s.
