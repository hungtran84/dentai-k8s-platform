# Security, Privacy & Clinical Compliance

Healthcare GenAI systems require **defense-in-depth** across network isolation, data privacy (HIPAA / GDPR alignment), and clinical safety guardrails.

---

## 1. PHI / PII Protection (Zero Raw PHI to LLM)

Every user prompt passes through **Microsoft Presidio** (`presidio-analyzer` + `presidio-anonymizer`) before entering RAG retrieval or vLLM inference:

- Detects and masks: patient names, phone numbers, email addresses, medical record numbers (MRN), dates of birth, national IDs, and street addresses.
- Replaces sensitive spans with deterministic placeholders (e.g., `<PERSON>`, `<PHONE_NUMBER>`, `<DATE_TIME>`) so the LLM answers the clinical/educational question without ever seeing raw patient identifiers.
- **Zero-retention inference:** vLLM does not persist prompts to disk; application logs strip raw user text and retain only anonymized telemetry and trace IDs.

---

## 2. Clinical Safety Guardrails

Clinical guardrails operate at **two gates** (pre-generation and post-generation), configured in `manifests/04-guardrails/guardrails-configmap.yaml`:

### Gate A — Pre-Generation Red-Flag Triage
If a patient message matches high-risk emergency indicators, the orchestrator **bypasses the LLM** and returns an immediate deterministic escalation response:

- Airway compromise, difficulty breathing or swallowing
- Rapidly spreading facial or neck swelling (suspected Ludwig's angina / deep space infection)
- Uncontrolled bleeding after extraction or trauma
- High fever with severe dental pain or facial swelling
- Avulsed (knocked-out) permanent tooth (time-critical emergency)

### Gate B — Post-Generation Policy Enforcement
- **Non-diagnosis & non-prescription check:** Blocks or rewrites definitive diagnostic claims or specific medication dosing instructions.
- **Citation enforcement:** Requires RAG-grounded responses to attach source document titles/IDs.
- **Mandatory disclaimer:** Appends a concise clinical disclaimer to every patient-facing stream.

---

## 3. Kubernetes & AWS Security Controls

| Control | Implementation |
|---|---|
| **Namespace & Network Isolation** | Default-deny `NetworkPolicy` in `dentai-gpu`; only `dentai-ai` pods (`ai-orchestrator`, `litellm`) can reach vLLM port `8000` |
| **Least-Privilege IAM (IRSA)** | Dedicated Kubernetes `ServiceAccount` per workload (`vllm-sa` has read-only access to the S3 model-weights prefix only) |
| **Encryption in Transit & at Rest** | TLS 1.3 at Ingress, AWS KMS encryption on S3 model bucket, EBS volumes, and RDS/PostgreSQL |
| **Non-Root Containers** | `runAsNonRoot: true`, dropped Linux capabilities, read-only root filesystem where supported |
| **Secret Management** | External Secrets Operator / AWS Secrets Manager recommended for production DB credentials and API keys (no secrets committed to Git) |
