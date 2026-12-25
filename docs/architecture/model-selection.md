# Model Selection Matrix

Selecting the right model for a dental and healthcare GenAI MVP balances **clinical accuracy**, **multilingual fluency** (English, Korean, Vietnamese, etc.), **multimodal capability** (dental photos/radiographs for clinician workflows), and **GPU VRAM cost**.

---

## Open-Weight Primary Models (Self-Hosted on vLLM)

| Model | Active / Total Params | Precision & VRAM | Recommended GPU (AWS) | Strengths | Best Fit |
|---|---|---|---|---|---|
| **MedGemma 2 E4B** | ~4B–8B effective (multimodal) | BF16 (~14–18 GB) | `g6.2xlarge` (1x L4 24 GB) | Purpose-built medical domain pretraining, text + image input, lowest Spot cost | **Default MVP / PoC** on single L4 Spot node |
| **MedGemma 2 26B MoE** | MoE (~26B total, sparse active) | 4-bit AWQ/FP8 (~18–22 GB) | `g6e.xlarge` (1x L40S 48 GB) | Deeper clinical reasoning & complex dental treatment Q&A with fast MoE throughput | **Higher-accuracy clinical MVP / Staging** |
| **Qwen3-30B-A3B** | 3B active / 30B total MoE | AWQ 4-bit (~18–20 GB) | `g6.2xlarge` (L4 24 GB) or `g6e.xlarge` (L40S 48 GB) | Exceptional multilingual fluency (EN/VI/KO/JA), strong tool-calling & RAG grounding | **Multilingual patient education & clinic operations** |

!!! tip "Switching Models On Demand"
    Each model variant has its own manifest under `manifests/02-inference-vllm/`. Switch between them with a single command:

    ```bash
    make deploy-inference MODEL=medgemma-e4b
    # or
    make deploy-inference MODEL=medgemma-26b-moe
    # or
    make deploy-inference MODEL=qwen3-30b
    ```

---

## Supporting Models (RAG & Safety)

| Role | Model | Runtime | Why Chosen |
|---|---|---|---|
| **Dense + Sparse Embeddings** | `BAAI/bge-m3` | TEI / CPU or shared GPU | 100+ languages, 8192-token context, supports dense + lexical matching for dental terminology |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-v2-m3` | TEI / CPU | Dramatically improves precision on top-20 hybrid candidates before context injection |
| **Safety Classifier (Optional)** | `google/shieldgemma-2` | vLLM / lightweight sidecar | Adds ML-based safety classification alongside deterministic clinical rules |

---

## Managed Fallback & LLM-as-a-Judge (AWS Bedrock)

While the primary inference path is **100% self-hosted on vLLM**, LiteLLM is configured with an optional **AWS Bedrock (Claude)** route for two specific purposes:

1. **Offline LLM-as-a-Judge evaluation:** Grading golden-set clinical answers for faithfulness, hallucination, and disclaimer adherence inside CI/CD and Langfuse.
2. **Optional HA fallback during Spot interruption:** Only enabled for non-PHI / redacted queries if a Spot GPU node is mid-replacement (2–3 min cold-start window) and the user opts into managed fallback.
