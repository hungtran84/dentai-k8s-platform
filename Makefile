SHELL := /bin/bash
.PHONY: help deploy-namespaces deploy-infra-gpu deploy-inference deploy-rag deploy-apps-spot deploy-rag-service deploy-guardrails deploy-orchestrator deploy-observability deploy-all         scale-down scale-up status validate docs-serve teardown-all

# Default model variant: medgemma-e4b | medgemma-26b-moe | qwen3-30b
MODEL ?= medgemma-e4b
NAMESPACE_AI ?= dentai-ai
NAMESPACE_GPU ?= dentai-gpu
NAMESPACE_OBS ?= dentai-obs

help: ## Show available on-demand deployment and operations targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-24s\033[0m %s\n", $$1, $$2}'

deploy-namespaces: ## Layer 00: Apply namespaces, ServiceAccounts, and NetworkPolicies
	kubectl apply -f manifests/00-namespace-rbac/namespaces.yaml
	kubectl apply -f manifests/00-namespace-rbac/service-accounts.yaml
	kubectl apply -f manifests/00-namespace-rbac/network-policies.yaml

deploy-infra-gpu: ## Layer 01: Install NVIDIA Device Plugin and Karpenter GPU Spot NodePool
	helm repo add nvdp https://nvidia.github.io/k8s-device-plugin --force-update
	helm upgrade --install nvidia-device-plugin nvdp/nvidia-device-plugin \
		--namespace kube-system \
		-f manifests/01-infra-gpu/nvidia-device-plugin-values.yaml
	kubectl apply -f manifests/01-infra-gpu/karpenter-ec2nodeclass-gpu.yaml
	kubectl apply -f manifests/01-infra-gpu/karpenter-nodepool-gpu-spot.yaml

deploy-inference: ## Layer 02: Deploy vLLM ($(MODEL)) and LiteLLM proxy
	kubectl apply -f manifests/02-inference-vllm/vllm-$(MODEL).yaml
	helm repo add litellm https://berriai.github.io/litellm-helm --force-update || true
	@echo "Tip: Install LiteLLM with: helm upgrade --install litellm oci://ghcr.io/berriai/litellm-helm -n $(NAMESPACE_AI) -f manifests/02-inference-vllm/litellm-values.yaml"
	@echo "Optional: Enable KEDA scale-to-zero with: kubectl apply -f manifests/02-inference-vllm/keda-scale-to-zero.yaml"

deploy-rag: ## Layer 03: Deploy pgvector schema, BGE-M3 embeddings, reranker, and Valkey
	kubectl apply -f manifests/03-rag-data/pgvector-schema-configmap.yaml
	kubectl apply -f manifests/03-rag-data/pgvector-init-job.yaml
	kubectl apply -f manifests/03-rag-data/embeddings-bge-m3.yaml
	kubectl apply -f manifests/03-rag-data/reranker-bge-v2-m3.yaml
	helm repo add valkey https://valkey.io/valkey-helm/ --force-update || true
	@echo "Tip: Install Valkey with: helm upgrade --install valkey oci://registry-1.docker.io/bitnamicharts/valkey -n $(NAMESPACE_AI) -f manifests/03-rag-data/valkey-values.yaml"

deploy-apps-spot: ## Layer 01: Install the Karpenter apps-spot Graviton CPU Spot NodePool for Layer 3 services
	kubectl apply -f manifests/01-infra-gpu/karpenter-ec2nodeclass-apps-spot.yaml
	kubectl apply -f manifests/01-infra-gpu/karpenter-nodepool-apps-spot.yaml

deploy-rag-service: ## Layer 03: Deploy RAG service, ingestion CronJob, and ACK serverless Aurora pgvector + Valkey
	kubectl apply -k manifests/03-rag-data/rag

deploy-guardrails: ## Layer 04: Deploy Microsoft Presidio (PHI/PII) and clinical safety policies
	kubectl apply -f manifests/04-guardrails/guardrails-configmap.yaml
	kubectl apply -f manifests/04-guardrails/presidio-analyzer.yaml
	kubectl apply -f manifests/04-guardrails/presidio-anonymizer.yaml

deploy-orchestrator: ## Layer 05: Deploy FastAPI AI Orchestrator and SSE Gateway
	kubectl apply -f manifests/05-orchestrator-gateway/ai-orchestrator-deployment.yaml
	kubectl apply -f manifests/05-orchestrator-gateway/gateway-ingress-sse.yaml

deploy-observability: ## Layer 06: Deploy vLLM ServiceMonitor, Prometheus alerts, and Grafana dashboard
	kubectl apply -f manifests/06-observability/vllm-servicemonitor.yaml
	kubectl apply -f manifests/06-observability/vllm-alerts.yaml
	kubectl apply -f manifests/06-observability/grafana-vllm-dashboard-cm.yaml
	@echo "Tip: Install Langfuse with: helm upgrade --install langfuse langfuse/langfuse -n $(NAMESPACE_OBS) -f manifests/06-observability/langfuse-values.yaml"

deploy-all: deploy-namespaces deploy-infra-gpu deploy-inference deploy-rag deploy-apps-spot deploy-rag-service deploy-guardrails deploy-orchestrator deploy-observability ## Deploy all layers in order

scale-down: ## FinOps: Scale vLLM GPU deployments to 0 so Karpenter terminates Spot GPU nodes
	kubectl -n $(NAMESPACE_GPU) scale deployment -l app.kubernetes.io/component=vllm --replicas=0

scale-up: ## FinOps: Scale vLLM $(MODEL) deployment back to 1 replica
	kubectl -n $(NAMESPACE_GPU) scale deployment vllm-$(MODEL) --replicas=1

status: ## Inspect pods, nodes, and GPU utilization across dentai namespaces
	@echo "=== GPU Nodes ==="
	kubectl get nodes -l workload-type=gpu-inference -o wide || true
	@echo "=== Inference Pods ($(NAMESPACE_GPU)) ==="
	kubectl -n $(NAMESPACE_GPU) get pods,svc -o wide || true
	@echo "=== AI App Pods ($(NAMESPACE_AI)) ==="
	kubectl -n $(NAMESPACE_AI) get pods,svc,hpa -o wide || true

validate: ## Validate all YAML manifests and run strict MkDocs build
	python3 -c 'import glob, yaml; files = sorted(glob.glob("manifests/**/*.yaml", recursive=True) + glob.glob(".github/workflows/*.yml") + ["mkdocs.yml"]); [list(yaml.safe_load_all(open(f))) for f in files]; print(f"YAML OK ({len(files)} files)")'
	mkdocs build --strict

docs-serve: ## Serve MkDocs site locally at http://127.0.0.1:8000
	mkdocs serve

teardown-all: ## Delete all deployed DentAI resources in reverse order
	kubectl delete -f manifests/06-observability/ --ignore-not-found || true
	kubectl delete -f manifests/05-orchestrator-gateway/ --ignore-not-found || true
	kubectl delete -f manifests/04-guardrails/ --ignore-not-found || true
	kubectl delete -f manifests/03-rag-data/ --ignore-not-found || true
	kubectl delete -f manifests/02-inference-vllm/ --ignore-not-found || true
	kubectl delete -f manifests/01-infra-gpu/karpenter-nodepool-gpu-spot.yaml --ignore-not-found || true
	kubectl delete -f manifests/01-infra-gpu/karpenter-ec2nodeclass-gpu.yaml --ignore-not-found || true
	kubectl delete -f manifests/00-namespace-rbac/ --ignore-not-found || true
