# Layer 02 — Self-Hosted Inference Plane (vLLM + LiteLLM + KEDA)

Provides three interchangeable vLLM deployment manifests:
- `vllm-medgemma-e4b.yaml` (default, 1x L4 24GB Spot, `replicas: 1`)
- `vllm-medgemma-26b-moe.yaml` (1x L40S 48GB Spot, 4-bit AWQ, `replicas: 0` by default)
- `vllm-qwen3-30b.yaml` (multilingual AWQ 4-bit, `replicas: 0` by default)

All variants pull pre-staged model weights from S3 using an `s5cmd` initContainer for 2–3 minute cold starts.
