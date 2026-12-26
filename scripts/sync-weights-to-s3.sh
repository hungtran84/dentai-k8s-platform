#!/usr/bin/env bash
set -euo pipefail

# Mirror a Hugging Face model repository to S3 once so Spot GPU pods avoid downloading from Hugging Face at startup.
# Usage:
#   export HF_TOKEN="hf_..."
#   export S3_BUCKET="s3://dentai-model-weights"
#   ./scripts/sync-weights-to-s3.sh google/medgemma-4b-it medgemma-e4b

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <hf-repo-id> <s3-prefix>" >&2
  exit 1
fi

HF_REPO="$1"
S3_PREFIX="$2"
S3_BUCKET="${S3_BUCKET:?Set S3_BUCKET, e.g. s3://dentai-model-weights}"
TMP_DIR="$(mktemp -d)"

trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading ${HF_REPO} into ${TMP_DIR}..."
huggingface-cli download "${HF_REPO}" --local-dir "${TMP_DIR}" --exclude "*.msgpack" "*.h5"

echo "Uploading weights to ${S3_BUCKET}/${S3_PREFIX}/..."
if command -v s5cmd >/dev/null 2>&1; then
  s5cmd --numworkers 16 cp "${TMP_DIR}/*" "${S3_BUCKET}/${S3_PREFIX}/"
else
  aws s3 sync "${TMP_DIR}" "${S3_BUCKET}/${S3_PREFIX}/"
fi

echo "Done! Weights mirrored to ${S3_BUCKET}/${S3_PREFIX}/"
