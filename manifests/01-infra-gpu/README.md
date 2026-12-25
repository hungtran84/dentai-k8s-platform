# Layer 01 — GPU Infrastructure (Karpenter Spot + NVIDIA Device Plugin)

Provisions on-demand `amd64` Bottlerocket NVIDIA GPU Spot nodes (`g6.2xlarge`, `g6.xlarge`, `g5.2xlarge`, `g6e.xlarge`) with `nvidia.com/gpu=true:NoSchedule` taints and automatic scale-to-zero consolidation after 5 minutes of being empty.

## Deploy

```bash
make deploy-infra-gpu
```

Update `role` and `karpenter.sh/discovery` tags in `karpenter-ec2nodeclass-gpu.yaml` to match your EKS cluster name before applying.
