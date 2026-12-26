# Layer 01 — GPU Infrastructure (Karpenter Spot + NVIDIA Device Plugin)

Provisions on-demand `amd64` Bottlerocket NVIDIA GPU Spot nodes (`g6.2xlarge`, `g6.xlarge`, `g5.2xlarge`, `g6e.xlarge`) with `nvidia.com/gpu=true:NoSchedule` taints and automatic scale-to-zero consolidation after 5 minutes of being empty.

## Deploy

```bash
make deploy-infra-gpu
```

## apps-spot CPU Pool

`karpenter-nodepool-apps-spot.yaml` and `karpenter-ec2nodeclass-apps-spot.yaml` add a Graviton (`arm64`) CPU **Spot** pool labelled `workloads/nodepool: apps-spot` and tainted `workloads/nodepool=apps-spot:NoSchedule`. The RAG service, its ingestion CronJob, and the pgvector schema init Job schedule onto this pool.

```bash
make deploy-apps-spot
```

Update `role` and `karpenter.sh/discovery` tags in `karpenter-ec2nodeclass-gpu.yaml` to match your EKS cluster name before applying.

## Dev GPU pool vs production Spot + On-Demand mix

The dev cluster runs vLLM on a single Spot GPU pool (`gpu-spot`, `g4dn.xlarge`, NVIDIA T4 16 GB). `karpenter-nodepool-gpu-spot.yaml` in this directory is the generic Spot template used by `make deploy-infra-gpu`.

For production, mix Spot and On-Demand without changing the dev apply flow. The examples live in `examples/`, which `kubectl apply -f manifests/01-infra-gpu/` does not recurse into, so they are only applied when referenced explicitly:

| Pattern | Files | Behaviour |
|---|---|---|
| **Mixed pool** | `examples/karpenter-nodepool-gpu-prod-mixed.yaml` | `karpenter.sh/capacity-type: ["spot", "on-demand"]`. Karpenter prefers Spot and falls back to On-Demand when Spot is unavailable. Protects scale-up, not a running Spot node from reclamation. |
| **Baseline On-Demand + burst Spot** | `examples/karpenter-nodepool-gpu-prod-baseline-od.yaml`, `examples/karpenter-nodepool-gpu-prod-burst-spot.yaml` | Keep the baseline replica on On-Demand (`gpu-prod-od`, higher `weight`), place burst replicas on Spot (`gpu-prod-spot`). Recommended for production HA. |

In both patterns the LiteLLM gateway keeps **vLLM as primary** and uses **Amazon Bedrock Nova Lite only as fallback** while vLLM is scaled to 0, not Ready, or no GPU node is available (see `manifests/02-inference-vllm/README.md`).
