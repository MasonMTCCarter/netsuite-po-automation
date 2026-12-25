#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
STAGING_DIR="$SCRIPT_DIR/_staging"
DATASET_SLUG="bluethirty4u/netsuite-po-synthetic-bench-500"
KAGGLE_BIN="${KAGGLE_BIN:-/Users/bluethirty4u/.local/bin/kaggle}"

export HOME="/Users/bluethirty4u"

echo "Staging synthetic benchmark dataset in $STAGING_DIR ..."
rm -rf "$STAGING_DIR"
mkdir -p "$STAGING_DIR/data" "$STAGING_DIR/netsuite_po"

cp "$SCRIPT_DIR/dataset-metadata.json" "$STAGING_DIR/dataset-metadata.json"
cp "$REPO_ROOT/benchmarks/evaluate.py" "$STAGING_DIR/evaluate.py"
cp "$SCRIPT_DIR/common.py" "$STAGING_DIR/common.py"

cp -R "$REPO_ROOT/benchmarks/data/train" "$STAGING_DIR/data/train"
cp -R "$REPO_ROOT/benchmarks/data/test" "$STAGING_DIR/data/test"
cp "$REPO_ROOT/benchmarks/data/variance_subset_ids.json" "$STAGING_DIR/data/variance_subset_ids.json"
cp "$REPO_ROOT/benchmarks/data/variance_subset_ids.json" "$STAGING_DIR/data/test/variance_subset_ids.json"

# Strip macOS Finder metadata files from staged corpus
find "$STAGING_DIR" -name ".DS_Store" -delete

# Bundle minimal netsuite_po helpers required by evaluate.py (no Streamlit dependency)
cp "$REPO_ROOT/src/netsuite_po/__init__.py" "$STAGING_DIR/netsuite_po/__init__.py"
cp "$REPO_ROOT/src/netsuite_po/schemas.py" "$STAGING_DIR/netsuite_po/schemas.py"
cp "$REPO_ROOT/src/netsuite_po/transforms.py" "$STAGING_DIR/netsuite_po/transforms.py"
cat > "$STAGING_DIR/netsuite_po/config.py" << 'EOF'
"""Minimal headless config stub for Kaggle evaluation harness."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from netsuite_po.schemas import ComboSplitRule


def parse_split_rules(raw_config: Any) -> list[ComboSplitRule]:
    """Normalize combo-split configuration from JSON string, list, or dict."""
    if not raw_config:
        return []
    parsed: Any = raw_config
    if isinstance(raw_config, str):
        stripped = raw_config.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return []
    entries = [parsed] if isinstance(parsed, (ComboSplitRule, dict)) else (parsed if isinstance(parsed, list) else [])
    rules: list[ComboSplitRule] = []
    for entry in entries:
        if isinstance(entry, ComboSplitRule):
            rules.append(entry)
        elif isinstance(entry, dict):
            try:
                rules.append(ComboSplitRule.model_validate(entry))
            except ValidationError:
                continue
    return rules
EOF

echo "Staged dataset size:"
du -sh "$STAGING_DIR"

if "$KAGGLE_BIN" datasets status "$DATASET_SLUG" >/dev/null 2>&1; then
    echo "Dataset $DATASET_SLUG exists; pushing new version..."
    "$KAGGLE_BIN" datasets version -p "$STAGING_DIR" -r zip -t -m "Update synthetic benchmark dataset"
else
    echo "Creating private dataset $DATASET_SLUG ..."
    "$KAGGLE_BIN" datasets create -p "$STAGING_DIR" -r zip -t
fi

echo "Waiting for dataset $DATASET_SLUG to reach 'ready' status..."
for _ in $(seq 1 30); do
    STATUS="$("$KAGGLE_BIN" datasets status "$DATASET_SLUG" 2>&1 || true)"
    echo "  status: $STATUS"
    if echo "$STATUS" | grep -qi "ready"; then
        echo "Dataset $DATASET_SLUG is ready."
        exit 0
    fi
    sleep 5
done

echo "ERROR: Dataset $DATASET_SLUG did not become ready within timeout." >&2
exit 1
