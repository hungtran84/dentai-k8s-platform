# On-Demand Deployment Guide

DentAI K8s Platform is designed for **fast, modular, on-demand deployment** using `kubectl`, `helm`, and the provided `Makefile`.

---

## Prerequisites

1. **Kubernetes cluster (EKS 1.31+)** with `kubectl` context configured and Karpenter `v1+` installed.
2. **S3 bucket** in the same AWS region as your cluster (for fast Spot GPU cold starts).
3. **PostgreSQL 16+ with `pgvector`** extension available (managed RDS or in-cluster dev Postgres).
4. **EKS Pod Identity** associations: `vllm-qwen3` with read-only `s3:GetObject` / `s3:ListBucket` on the model weights prefix, and `litellm` with `bedrock:InvokeModel` / `bedrock:InvokeModelWithResponseStream` on the fallback inference profile only.
5. **Regional ECR mirror** of the vLLM image (`dentai-vllm-openai:v0.19.1`).
6. **KEDA** and **kube-prometheus-stack** (Prometheus scraping LiteLLM `/metrics` through the `ServiceMonitor`).

---

## Step 1: Mirror Model Weights to S3 (One-Time)

Downloading multi-gigabyte weights from Hugging Face on every Spot cold start is slow and risks rate limits. Mirror weights once into private S3 in the same region (the staged `Qwen/Qwen3-8B-AWQ` copy is 5.7 GiB and downloads in ~46s):

```bash
export HF_TOKEN="hf_your_token_here"
export S3_BUCKET="s3://dentai-model-weights"
./scripts/sync-weights-to-s3.sh google/medgemma-4b-it medgemma-e4b
```

---

## Step 2: On-Demand Deployment Sequence (L1 → L2 → L3)

=== "Using Makefile (Recommended)"

    ```bash
    # Layer 1: Compute & GPU Infra (steps 00-01)
    make deploy-namespaces
    make deploy-infra-gpu

    # Layer 2: Model Inference (step 02 — MedGemma 2 E4B on single L4 Spot)
    make deploy-inference MODEL=medgemma-e4b

    # Or the 24/7 T4 profile: Qwen3-8B-AWQ + LiteLLM (vLLM primary, Bedrock fallback)
    # + KEDA Prometheus traffic-threshold scaling
    kubectl apply -f manifests/02-inference-vllm/vllm-qwen3-8b-awq.yaml
    kubectl apply -f manifests/02-inference-vllm/litellm-gateway.yaml
    kubectl apply -f manifests/02-inference-vllm/vllm-qwen3-scaledobject.yaml

    # Layer 3: AI App & Platform (steps 03-06 — peer components on arm64 CPU)
    make deploy-rag
    make deploy-apps-spot
    make deploy-rag-service
    make deploy-guardrails
    make deploy-orchestrator
    kubectl apply -f manifests/05-orchestrator-gateway/chat-ui.yaml
    make deploy-observability
    ```

=== "Raw kubectl / helm"

    ```bash
    kubectl apply -f manifests/00-namespace-rbac/
    helm upgrade --install nvidia-device-plugin nvdp/nvidia-device-plugin \
      -n kube-system -f manifests/01-infra-gpu/nvidia-device-plugin-values.yaml
    kubectl apply -f manifests/01-infra-gpu/karpenter-ec2nodeclass-gpu.yaml
    kubectl apply -f manifests/01-infra-gpu/karpenter-nodepool-gpu-spot.yaml
    kubectl apply -f manifests/02-inference-vllm/vllm-medgemma-e4b.yaml
    kubectl apply -f manifests/03-rag-data/
    kubectl apply -f manifests/04-guardrails/
    kubectl apply -f manifests/05-orchestrator-gateway/
    kubectl apply -f manifests/06-observability/
    ```

---

## Step 3: Verify & Smoke Test

```bash
# Check GPU node provisioning and pod readiness (~8.5 min clean cold start on a fresh GPU node;
# Bedrock Nova Lite answers meanwhile in the 24/7 profile)
make status

# Port-forward AI Orchestrator and run SSE smoke test
kubectl -n dentai-ai port-forward svc/ai-orchestrator 8080:8080 &
./scripts/smoke-test.sh http://localhost:8080
```

---

## Step 4: Scale Down After Testing (Zero Idle GPU Spend)

```bash
make scale-down
```

Karpenter detects the empty GPU node and terminates the Spot EC2 instance automatically. In the 24/7 profile KEDA does this on its own after 15 minutes below the traffic threshold.
