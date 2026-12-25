"""DentAI K8s Platform — Minimal FastAPI AI Orchestrator MVP.

Pipeline:
1. PHI/PII redaction via Microsoft Presidio (graceful fallback if unavailable in local dev)
2. Deterministic clinical red-flag emergency triage
3. Hybrid RAG retrieval hook (pgvector / BGE-M3 stub ready for DB wiring)
4. OpenAI-compatible SSE streaming from self-hosted vLLM
5. Mandatory citations and non-diagnosis clinical disclaimer
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import yaml
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")
VLLM_MODEL = os.getenv("VLLM_MODEL", "medgemma-e4b")
PRESIDIO_ANALYZER_URL = os.getenv("PRESIDIO_ANALYZER_URL", "").rstrip("/")
PRESIDIO_ANONYMIZER_URL = os.getenv("PRESIDIO_ANONYMIZER_URL", "").rstrip("/")
POLICY_PATH = Path(os.getenv("GUARDRAILS_POLICY_PATH", "/etc/dentai/guardrails/policy.yaml"))

DEFAULT_POLICY: dict[str, Any] = {
    "non_diagnosis_disclaimer": (
        "This response is for general dental education and workflow support only. "
        "It is not a medical diagnosis or prescription. Please consult a licensed "
        "dentist or healthcare professional for clinical advice."
    ),
    "emergency_escalation_message": (
        "Your message mentions symptoms that may indicate a dental or medical emergency "
        "(such as difficulty breathing or swallowing, rapidly spreading facial/neck swelling, "
        "uncontrolled bleeding, or high fever). Please seek immediate emergency care now."
    ),
    "red_flag_patterns": [
        "difficulty breathing",
        "trouble breathing",
        "difficulty swallowing",
        "facial swelling",
        "neck swelling",
        "uncontrolled bleeding",
        "won't stop bleeding",
        "knocked out tooth",
        "high fever",
    ],
}


def load_policy() -> dict[str, Any]:
    if POLICY_PATH.is_file():
        with POLICY_PATH.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
            return {**DEFAULT_POLICY, **loaded}
    return DEFAULT_POLICY


POLICY = load_policy()
app = FastAPI(title="DentAI AI Orchestrator", version="0.1.0")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    persona: str = Field(default="patient", pattern="^(patient|clinician)$")
    language: str = Field(default="en", max_length=16)


def sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def redact_phi(client: httpx.AsyncClient, text: str) -> tuple[str, bool]:
    """Mask PHI/PII via Microsoft Presidio when configured."""
    if not PRESIDIO_ANALYZER_URL or not PRESIDIO_ANONYMIZER_URL:
        return text, False
    try:
        analyze_resp = await client.post(
            f"{PRESIDIO_ANALYZER_URL}/analyze",
            json={"text": text, "language": "en"},
            timeout=5.0,
        )
        analyze_resp.raise_for_status()
        results = analyze_resp.json()
        if not results:
            return text, False

        anon_resp = await client.post(
            f"{PRESIDIO_ANONYMIZER_URL}/anonymize",
            json={"text": text, "analyzer_results": results},
            timeout=5.0,
        )
        anon_resp.raise_for_status()
        return anon_resp.json().get("text", text), True
    except httpx.HTTPError:
        return text, False


def detect_red_flag(text: str) -> str | None:
    lowered = text.lower()
    for pattern in POLICY["red_flag_patterns"]:
        if pattern.lower() in lowered:
            return pattern
    return None


async def retrieve_dental_context(query: str) -> list[dict[str, str]]:
    """Hook for pgvector + BGE-M3 hybrid RAG retrieval (stubbed for MVP skeleton)."""
    _ = query
    return [
        {
            "doc_id": "dental-postop-001",
            "title": "Standard Post-Extraction Patient Care Guidelines",
            "snippet": (
                "Bite gently on sterile gauze for 30-45 minutes, avoid vigorous rinsing "
                "or drinking through a straw for 24 hours, and contact a dentist if "
                "bleeding persists or swelling worsens after 48 hours."
            ),
        }
    ]


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "model": VLLM_MODEL}


@app.post("/v1/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    async def event_generator() -> AsyncIterator[str]:
        async with httpx.AsyncClient() as client:
            sanitized_prompt, phi_masked = await redact_phi(client, req.message)
            yield sse_event("meta", {"phi_masked": phi_masked, "persona": req.persona})

            matched_flag = detect_red_flag(sanitized_prompt)
            if matched_flag:
                yield sse_event(
                    "escalation",
                    {
                        "red_flag": matched_flag,
                        "message": POLICY["emergency_escalation_message"],
                    },
                )
                yield sse_event("done", {"disclaimer": POLICY["non_diagnosis_disclaimer"]})
                return

            chunks = await retrieve_dental_context(sanitized_prompt)
            context_block = "\n".join(
                f"[{c['doc_id']}] {c['title']}: {c['snippet']}" for c in chunks
            )

            system_prompt = (
                "You are a careful dental education and clinical workflow assistant. "
                "Answer using the provided knowledge context when relevant. "
                "Never diagnose conditions or prescribe medication dosages. "
                "Always encourage consulting a licensed dentist for personal clinical decisions.\n\n"
                f"Reference Context:\n{context_block}"
            )

            payload = {
                "model": VLLM_MODEL,
                "stream": True,
                "temperature": 0.2,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": sanitized_prompt},
                ],
            }

            try:
                async with client.stream(
                    "POST",
                    f"{VLLM_BASE_URL}/chat/completions",
                    json=payload,
                    timeout=90.0,
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk_json = json.loads(data_str)
                        delta = (
                            chunk_json.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content")
                        )
                        if delta:
                            yield sse_event("token", {"text": delta})
            except httpx.HTTPError as exc:
                yield sse_event(
                    "error",
                    {
                        "message": f"Upstream vLLM inference unavailable: {exc.__class__.__name__}"
                    },
                )

            yield sse_event(
                "done",
                {
                    "citations": [{"doc_id": c["doc_id"], "title": c["title"]} for c in chunks],
                    "disclaimer": POLICY["non_diagnosis_disclaimer"],
                },
            )

    return StreamingResponse(event_generator(), media_type="text/event-stream")
