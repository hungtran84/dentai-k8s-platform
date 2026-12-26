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
