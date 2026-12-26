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

The primary inference path is **self-hosted vLLM (`Qwen/Qwen3-8B-AWQ` on a T4 16 GB GPU)**. LiteLLM routes every request to vLLM first and uses **Amazon Bedrock Nova Lite (`apac.amazon.nova-lite-v1:0`)** only as a fallback:

1. **Fallback while vLLM is unavailable:** when vLLM is scaled to `0`, not Ready, or no GPU Spot node is available, LiteLLM answers from Bedrock Nova Lite in about **0.35–1.93s**. `additional_drop_params: ["chat_template_kwargs"]` removes the Qwen-only field that Bedrock rejects.
2. **Automatic return to primary:** `cooldown_time: 30` makes LiteLLM retry vLLM after 30s, so once vLLM is Ready traffic returns to it (measured **3.2s**, no fallback).
3. **Offline LLM-as-a-Judge evaluation:** Bedrock can also grade golden-set clinical answers for faithfulness, hallucination, and disclaimer adherence inside CI/CD and Langfuse.
