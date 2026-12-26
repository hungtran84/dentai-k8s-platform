# Layer 05 — AI Orchestrator & SSE Gateway

Deploys the FastAPI AI Orchestrator (with HPA) and an Ingress resource tuned for SSE streaming (`proxy-buffering: off`, 300s read timeout, rate limiting).

## Chat UI

`chat-ui.yaml` deploys a small static chat page (nginx) on the `apps-spot` pool for testing the RAG pipeline.
It serves a self-contained `index.html` and proxies `/api/` to `rag-service:8080`, whose `POST /v1/chat`
retrieves context and calls the LiteLLM gateway, which sends requests to vLLM (primary) and falls back to Amazon Bedrock while vLLM is scaled to 0 or not Ready.
Proxy timeouts are 900s to tolerate GPU cold starts.

```bash
kubectl apply -f manifests/05-orchestrator-gateway/chat-ui.yaml
kubectl -n dentai-ai port-forward svc/chat-ui 8080:80
# open http://localhost:8080
```
