#!/usr/bin/env bash
set -euo pipefail

# Launch K3b (Contender E QLoRA + Contender B Zero-Shot on Tier-R n=35) via google-colab-cli.
# Usage:
#   ./benchmarks/colab/run_k3b_colab.sh        # defaults to T4
#   ./benchmarks/colab/run_k3b_colab.sh L4     # faster (Colab Pro compute units)

GPU="${1:-T4}"
SESSION="k3b-tier-r"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_LOCAL="${REPO_ROOT}/benchmarks/runs/real_world/colab/k3b_qlora_tier_r"
STAGE="/tmp/k3b_colab_stage"
BUNDLE="/tmp/k3b_colab_bundle.tar.gz"
COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"

if [[ ! -x "$COLAB_BIN" ]]; then
  echo "ERROR: colab CLI not found at $COLAB_BIN" >&2
  exit 1
fi

echo "[1/5] Staging Tier-R + LoRA bundle..."
rm -rf "$STAGE" "$BUNDLE"
mkdir -p "$STAGE/code" "$STAGE/real_world" "$OUT_LOCAL"
cp "${REPO_ROOT}/benchmarks/kaggle/common.py" "$STAGE/code/common.py"
cp "${REPO_ROOT}/benchmarks/evaluate.py" "$STAGE/code/evaluate.py"
cp -R "${REPO_ROOT}/src/netsuite_po" "$STAGE/code/netsuite_po"
cp "${REPO_ROOT}/benchmarks/data/real_world/manifest.jsonl" "$STAGE/real_world/manifest.jsonl"
cp -R "${REPO_ROOT}/benchmarks/data/real_world/quotes" "$STAGE/real_world/quotes"
cp -R "${REPO_ROOT}/benchmarks/runs/synthetic/modal/k3_qlora/lora_adapter" "$STAGE/lora_adapter"
cp "${REPO_ROOT}/benchmarks/kaggle/kernels/kernel-3b-qlora-tier-r/run_kernel_3b_tier_r.py" "$STAGE/run_kernel_3b_tier_r.py"
tar -czf "$BUNDLE" -C "$STAGE" .
ls -lh "$BUNDLE"

cleanup() {
  echo "[cleanup] Stopping Colab session '${SESSION}'..."
  "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[2/5] Creating Colab ${GPU} session '${SESSION}'..."
"$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"

echo "[3/5] Uploading bundle (66 MB) to /content/k3b_colab_bundle.tar.gz..."
"$COLAB_BIN" upload -s "$SESSION" "$BUNDLE" /content/k3b_colab_bundle.tar.gz

echo "[4/5] Running K3b Tier-R eval on Colab ${GPU} (streaming output)..."
"$COLAB_BIN" exec -s "$SESSION" --timeout 0 -f "${REPO_ROOT}/benchmarks/colab/colab_k3b_runner.py"

echo "[5/5] Downloading outputs to ${OUT_LOCAL}..."
for fname in \
  contender_e_qlora_tier_r_predictions.jsonl \
  contender_e_qlora_tier_r_eval.json \
  contender_b_qwen7b_tier_r_predictions.jsonl \
  contender_b_qwen7b_tier_r_eval.json \
  tier_r_transfer_summary.json
do
  "$COLAB_BIN" download -s "$SESSION" "/content/k3b_out/${fname}" "${OUT_LOCAL}/${fname}"
done

echo "Done! Results saved to: ${OUT_LOCAL}"
ls -lh "$OUT_LOCAL"
