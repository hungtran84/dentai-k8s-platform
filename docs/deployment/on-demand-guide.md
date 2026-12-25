# On-Demand Deployment Guide

DentAI K8s Platform is designed for **fast, modular, on-demand deployment** using `kubectl`, `helm`, and the provided `Makefile`.

---

## Prerequisites

1. **Kubernetes cluster (EKS 1.31+)** with `kubectl` context configured and Karpenter `v1+` installed.
2. **S3 bucket** in the same AWS region as your cluster (for fast Spot GPU cold starts).
3. **PostgreSQL 16+ with `pgvector`** extension available (managed RDS or in-cluster dev Postgres).
4. **IAM Role (IRSA)** attached to `vllm-sa` with `s3:GetObject` and `s3:ListBucket` on your model weights bucket.

---

## Step 1: Mirror Model Weights to S3 (One-Time)

Downloading multi-gigabyte weights directly from Hugging Face on every Spot cold start wastes 10–15 minutes and risks rate limits. Mirror weights once into S3 in the same region:

```bash
export HF_TOKEN="hf_your_token_here"
export S3_BUCKET="s3://dentai-model-weights"
./scripts/sync-weights-to-s3.sh google/medgemma-4b-it medgemma-e4b
```

---

## Step 2: Deploy Layer by Layer

=== "Using Makefile (Recommended)"

    ```bash
    # Layer 00: Namespaces, RBAC, NetworkPolicies
    make deploy-namespaces

    # Layer 01: NVIDIA Device Plugin + Karpenter GPU Spot NodePool
    make deploy-infra-gpu

    # Layer 02: vLLM (MedGemma 2 E4B on single L4 Spot)
    make deploy-inference MODEL=medgemma-e4b

    # Layer 03: Hybrid RAG (pgvector schema, BGE-M3, Reranker)
    make deploy-rag

    # Layer 04: Presidio PHI/PII + Clinical Safety Config
    make deploy-guardrails

    # Layer 05: FastAPI AI Orchestrator + SSE Ingress
    make deploy-orchestrator

    # Layer 06: Prometheus ServiceMonitor, Alerts, Grafana Dashboard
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
# Check GPU node provisioning and pod readiness (~2-3 min on Spot cold start)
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

Karpenter detects the empty GPU node and terminates the Spot EC2 instance automatically after 5 minutes.
