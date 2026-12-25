# Layer 05 — AI Orchestrator & SSE Gateway

Deploys the FastAPI AI Orchestrator (with HPA) and an Ingress resource tuned for SSE streaming (`proxy-buffering: off`, 300s read timeout, rate limiting).
