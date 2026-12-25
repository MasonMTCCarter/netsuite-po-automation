#!/usr/bin/env bash
set -euo pipefail

export HOME="${HOME:-/Users/bluethirty4u}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

RG="${AZURE_RG:-rg-mason.mtc.carter-2464}"
ACCOUNT="${AZURE_AI_ACCOUNT:-automated-coder-resource}"

ensure_deployment() {
  local dep_name="$1"
  local model_name="$2"
  local model_version="$3"
  local model_format="$4"
  local sku_cap="$5"

  if az cognitiveservices account deployment show \
    -g "$RG" -n "$ACCOUNT" --deployment-name "$dep_name" >/dev/null 2>&1; then
    echo "[skip] Deployment '$dep_name' already exists on $ACCOUNT."
    return 0
  fi

  echo "[create] Deploying $dep_name ($model_name v$model_version, GlobalStandard cap=$sku_cap)..."
  az cognitiveservices account deployment create \
    -g "$RG" -n "$ACCOUNT" \
    --deployment-name "$dep_name" \
    --model-name "$model_name" \
    --model-version "$model_version" \
    --model-format "$model_format" \
    --sku-name "GlobalStandard" \
    --sku-capacity "$sku_cap" \
    -o none
}

# Pay-per-token GlobalStandard deployments (zero idle hosting cost)
ensure_deployment "gpt-4.1-mini" "gpt-4.1-mini" "2025-04-14" "OpenAI" 100
ensure_deployment "gpt-oss-120b" "gpt-oss-120b" "4" "OpenAI-OSS" 500
ensure_deployment "llama-3.3-70b" "Llama-3.3-70B-Instruct" "9" "Meta" 20

echo ""
echo "Active deployments on $ACCOUNT ($RG):"
az cognitiveservices account deployment list -g "$RG" -n "$ACCOUNT" \
  --query "[].{name:name, model:properties.model.name, version:properties.model.version, sku:sku.name, cap:sku.capacity}" \
  -o table
