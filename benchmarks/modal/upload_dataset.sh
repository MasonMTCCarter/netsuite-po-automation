#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
STAGE_DIR="/tmp/netsuite-po-modal-stage"
VOLUME_NAME="${MODAL_VOLUME_NAME:-netsuite-po-bench-vol}"
MODAL_BIN="${MODAL_BIN:-/Users/bluethirty4u/.local/bin/modal}"

export HOME="/Users/bluethirty4u"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/netsuite_po"

cp -R "$REPO_ROOT/benchmarks/data" "$STAGE_DIR/data"
cp "$REPO_ROOT/benchmarks/evaluate.py" "$STAGE_DIR/evaluate.py"
cp "$REPO_ROOT/benchmarks/kaggle/common.py" "$STAGE_DIR/common.py"

cat > "$STAGE_DIR/netsuite_po/__init__.py" <<'EOF'
"""Minimal headless netsuite_po package for Modal benchmark evaluation."""
EOF

cat > "$STAGE_DIR/netsuite_po/config.py" <<'EOF'
"""Headless column schema constants for benchmarks/evaluate.py."""

OUTPUT_COLUMNS: list[str] = [
    "Line Item",
    "Customer/Project",
    "Custom WBS Task",
    "PO",
    "PR #",
    "Manufacturer Part Number",
    "Item Description",
    "Qty",
    "Cost Price",
    "Amount",
    "Confidence Score",
]
EOF

echo "=== Ensuring Modal Volume '$VOLUME_NAME' exists ==="
"$MODAL_BIN" volume create "$VOLUME_NAME" 2>/dev/null || true

echo "=== Uploading staged benchmark dataset to modal://$VOLUME_NAME/dataset ==="
"$MODAL_BIN" volume put --force "$VOLUME_NAME" "$STAGE_DIR" /dataset

rm -rf "$STAGE_DIR"
echo "Done uploading dataset to Modal Volume '$VOLUME_NAME'."
