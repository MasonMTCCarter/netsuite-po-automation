#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_ROOT="${1:-$REPO_ROOT/benchmarks/runs/synthetic/modal}"
MANIFEST="$REPO_ROOT/benchmarks/data/test/manifest.jsonl"
VOLUME_NAME="${MODAL_VOLUME_NAME:-netsuite-po-bench-vol}"
MODAL_BIN="${MODAL_BIN:-/Users/bluethirty4u/.local/bin/modal}"

export HOME="/Users/bluethirty4u"

mkdir -p "$OUT_ROOT"
echo "=== Downloading outputs from modal://$VOLUME_NAME/outputs to $OUT_ROOT ==="
"$MODAL_BIN" volume get --force "$VOLUME_NAME" /outputs "$OUT_ROOT" || echo "(No /outputs yet)"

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
