#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_ROOT="${1:-$REPO_ROOT/benchmarks/runs/synthetic/kaggle}"
MANIFEST="$REPO_ROOT/benchmarks/data/test/manifest.jsonl"
KAGGLE_BIN="${KAGGLE_BIN:-/Users/bluethirty4u/.local/bin/kaggle}"

export HOME="/Users/bluethirty4u"

KERNELS=(
    "bluethirty4u/netsuite-po-bench-k1-ocr-text"
    "bluethirty4u/netsuite-po-bench-k2-vlm-zeroshot"
    "bluethirty4u/netsuite-po-bench-k2b-vlm-7b"
    "bluethirty4u/netsuite-po-bench-k3-qlora-finetune"
)

mkdir -p "$OUT_ROOT"

for SLUG in "${KERNELS[@]}"; do
    NAME="${SLUG#*/}"
    DEST="$OUT_ROOT/$NAME"
    mkdir -p "$DEST"
    echo "=== Checking $SLUG ==="
    STATUS="$("$KAGGLE_BIN" kernels status "$SLUG" 2>&1 || true)"
    echo "  $STATUS"
    echo "  Downloading outputs to $DEST ..."
    "$KAGGLE_BIN" kernels output "$SLUG" -p "$DEST" || echo "  (No outputs yet for $SLUG)"
done

echo ""
echo "=== Running local benchmarks/evaluate.py on downloaded predictions ==="
cd "$REPO_ROOT"
FOUND=0
while IFS= read -r PRED_FILE; do
    FOUND=1
    REL_NAME="$(basename "$PRED_FILE" .jsonl)"
    PARENT_NAME="$(basename "$(dirname "$PRED_FILE")")"
    REPORT_PATH="$OUT_ROOT/${PARENT_NAME}_${REL_NAME}_eval.json"
    echo "--- Evaluating $PARENT_NAME/$REL_NAME ---"
    uv run python benchmarks/evaluate.py \
        --manifest "$MANIFEST" \
        --predictions "$PRED_FILE" \
        --output-json "$REPORT_PATH" >/dev/null
    echo "  Wrote $REPORT_PATH"
done < <(find "$OUT_ROOT" -type f -name "*predictions*.jsonl" | sort)

if [ "$FOUND" -eq 0 ]; then
    echo "No *predictions*.jsonl files found under $OUT_ROOT yet."
fi
