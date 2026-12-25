#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-http://localhost:8080}"

echo "=== 1. Health Check ==="
curl -fsS "${BASE_URL}/healthz"
echo -e "\n"

echo "=== 2. Red-Flag Emergency Escalation Test ==="
curl -fsSN -X POST "${BASE_URL}/v1/chat/stream" \
  -H "Content-Type: application/json" \
  -d '{"message":"I have severe facial swelling and trouble swallowing after my tooth extraction.","persona":"patient"}'
echo -e "\n"

echo "=== 3. Standard Patient Education SSE Stream Test ==="
curl -fsSN -X POST "${BASE_URL}/v1/chat/stream" \
  -H "Content-Type: application/json" \
  -d '{"message":"What should I eat during the first 24 hours after a wisdom tooth extraction?","persona":"patient"}'
echo ""
