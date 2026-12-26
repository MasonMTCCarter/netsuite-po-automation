# NetSuite PO Extraction Benchmark Harness

Reproducible evaluation harness for the KU Spring 2027 Undergraduate Research Symposium comparing open-weight, Azure cloud, free-tier API, and frontier vision/text models on synthetic and public zero-NDA vendor quotes.

## Directory Layout

- `catalog.py`, `scenarios.py`, `renderers.py`, `generate_corpus.py` — synthetic vendor quote corpus generator (500 train / 500 test + 100-quote variance subset).
- `evaluate.py` — unified line-item F1, hybrid schema validity, PR hallucination, and freight/tax leakage scorer.
- `human_baseline/` — timed, blinded local split-screen workstation (`H1`) capturing full manual-entry process telemetry alongside `evaluate.py`-compatible predictions.
- `azure/` — Azure AI Document Intelligence (`doc_intelligence.py`) and Azure AI Foundry (`run_foundry_models.py`, `setup_deployments.sh`) runners (`F1–F4`).
- `free_apis/` — hosted API runners for Cloudflare Workers AI (`run_cloudflare_models.py`), Groq (`run_groq_models.py`), and Google AI Studio Gemini (`run_gemini_models.py`).
- `kaggle/` — Kaggle GPU kernels (`A–E`), dataset staging (`prepare_dataset.sh`), Kaggle Community Benchmarks frontier harness (`kbench_frontier_eval.py`, `G1+`), and result puller (`pull_results.sh`).
- `modal/` — Modal GPU runners for Qwen2.5-VL-7B (`run_k2b_vlm_7b.py`) and QLoRA fine-tuning (`run_k3_qlora.py`), plus upload/pull scripts.
- `data/` *(gitignored)* — local `train/`, `test/`, `real_world/` corpora and `variance_subset_ids.json`.
- `runs/` *(gitignored)* — local run outputs organized by split:
  - `runs/synthetic/{azure,kaggle,modal}/`
  - `runs/real_world/{azure,cloudflare,gemini,groq,kaggle}/`

## Contender Taxonomy

- **Tier 1 (Local / Open-Weight):** `A` (Docling heuristics), `B` (Docling + Qwen2.5-7B), `C` (Qwen2.5-VL-3B), `D` (Qwen2.5-VL-7B), `E` (Qwen2.5-7B QLoRA).
- **Tier 2 (Azure Cloud):** `F1` (Document Intelligence `prebuilt-invoice`), `F2` (`gpt-4.1-mini`), `F3` (`gpt-oss-120b`), `F4` (`Llama-3.3-70B-Instruct`).
- **Tier 3 (Frontier Cloud & Hosted APIs):** `G1+` (Kaggle Community Benchmarks + Gemini / Groq / Cloudflare Workers AI real-world sweeps).
- **Human Baseline:** `H1` (10-quote timed manual spreadsheet trial).

## Common Commands

```bash
# Generate synthetic corpus into benchmarks/data/
.venv/bin/python benchmarks/generate_corpus.py

# Score any predictions.jsonl against a manifest
.venv/bin/python benchmarks/evaluate.py \
  --manifest benchmarks/data/test/manifest.jsonl \
  --predictions benchmarks/runs/synthetic/azure/contender_azure_gpt_4_1_mini_predictions.jsonl

# Run timed, blinded H1 human manual baseline (10 quotes: 2 per archetype)
.venv/bin/python -m benchmarks.human_baseline.server \
  --manifest benchmarks/data/real_world/manifest.jsonl \
  --output-dir benchmarks/runs/real_world/human \
  --n-per-archetype 2 \
  --seed 2027 \
  --participant P1

# Lint & test gate
.venv/bin/ruff check src tests benchmarks
.venv/bin/pytest
```
