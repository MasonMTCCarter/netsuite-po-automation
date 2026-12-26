# KU Spring 2027 Symposium — Benchmark Findings & Checkpoint Summary

- **Snapshot Timestamp:** 2026-12-25 18:05 CST
- **Repository:** `/Users/bluethirty4u/Projects/NetSuite-PO-Generator-Public`
- **Data Policy:** 100% synthetic procurement quotes (500 train / 500 test + 35 synthetic/public-distributor real-world benchmark quotes; zero proprietary or employer data).
- **Evidence Base:** 34 completed evaluation JSON reports across `benchmarks/runs/` (`azure/`, `azure_real_world/`, `cloudflare_real_world/`, `kaggle/`, `modal/`) plus 21/35 newly checkpointed `gemini-helium` real-world predictions (`benchmarks/runs/gemini_real_world/`).

---

## 1. Core Research Conclusions

1. **Deterministic Hybrid Guardrails Are the Primary Reliability Driver.**
   Raw LLM JSON output fails NetSuite schema/business-rule validation **21%–75%** of the time across every model tested (peak raw pass rate: **79.0%** for `gpt-oss-120b`, **74.2%** for `gpt-4.1-mini`, **69.0%** for `Gemini 3.8 Flash`). Adding the deterministic post-hybrid normalization and validation layer lifts NetSuite validity by **+19.6 to +64.0 percentage points**, bringing top contenders to **97.0%–100.0%** ERP-ready validity.

2. **Output-Token Ceilings Cause Silent, Catastrophic Multi-Page Failure (Controlled Ablation).**
   On 15–35 line-item `multipage_pdf` quotes, low output ceilings cause precision to stay near **0.98–0.99** while recall collapses silently:
   - **`gpt-4.1-mini` (`F2`):** Raising `max_tokens` from `2500` → `6144` jumped `multipage_pdf` MPN F1 from **0.2602 → 0.9960** (+73.6 pp), lifting overall MPN F1 from **0.7424 → 0.9884** and post-hybrid validity from **84.0% → 100.0%**.
   - **`Llama-3.3-70B` (`F4`):** Raising `max_tokens` from `2500` → `6144` jumped `multipage_pdf` MPN F1 from **0.2231 → 0.8324** (+60.9 pp), lifting overall MPN F1 from **0.6901 → 0.8879**.
   - **Local 7B models (`B` Qwen2.5-7B & `D` Qwen2.5-VL-7B):** Both still score **0.0000 F1 on `multipage_pdf`** due to the `2048`-token cap despite scoring **0.94–0.996** on single-page `digital_pdf`, `html_xls`, and `email_txt`.

3. **Open-Weight Models Match Proprietary Accuracy While Winning on Speed and Abstention Safety.**
   - On the 500-quote synthetic set, **`gpt-oss-120b` (`F3`)** reaches **97.5% MPN F1 / 99.6% validity** at **1.83s median latency** (p95 **5.03s**)—**3.7× faster** than `gpt-4.1-mini` (6.73s) and **9.5× faster** than `Gemini 3.8 Flash` (17.35s), while cutting blank-PR hallucination **4.2×** (**8.1%** vs. **34.2%**).
   - On the 35-quote real-world set, open-weight **`Llama-4-Scout-17B-16E-Instruct`** (Cloudflare Workers AI) leads all completed `n=35` runs at **95.2% MPN F1** (**80.9%** on `scanned_pdf`), though with higher PR hallucination (**33.3%**) and minor freight leakage (**5.3%**).

4. **Synthetic-to-Real-World Domain Shift Exposes `scanned_pdf`—and Proves Native Vision's Value.**
   Moving from synthetic to real-world distributor quotes drops text-pipeline LLM MPN F1 by **~15 points** (`gpt-4.1-mini` text: `98.8% → 83.8%`; `gpt-oss-120b`: `97.5% → 82.3%`), driven almost entirely by `scanned_pdf` OCR degradation. Switching `gpt-4.1-mini` to **native vision** jumps real-world `scanned_pdf` MPN F1 by **+23.1 pp** (**46.7% → 69.8%**), raises overall real-world MPN F1 by **+8.3 pp** (**83.8% → 92.0%**), eliminates PR hallucinations (**3.3% → 0.0%**), and doubles split-shipment consolidation (**50% → 100%**) at virtually identical latency (**4.55s** vs. **4.23s**). Conversely, `Phi-4-multimodal` fails in both text (**19.9%**) and vision (**27.7%**), demonstrating a clear model-capacity floor for multimodal extraction.

5. **Legacy Cloud OCR Fails Modern Procurement Formats, and Standard F1 Hides Operational Risk.**
   - **`Azure Doc Intelligence (prebuilt-invoice)` (`F1`)** scores **35.5% MPN F1** (synthetic) and **34.2%** (real-world) due to **0.0%** support for `html_xls` and `email_txt`, **53.9%** freight/tax leakage into line items on synthetic quotes, and **0.0%** split-shipment consolidation. Even local `Docling` heuristics (`A`, **80.9% F1**, **0.95s** median) outperform it on digital PDFs and emails.
   - **Self-reported confidence is uncalibrated:** `confidence_error_capture` F1 is **0.000–0.020** across nearly all LLMs on synthetic data (notable exception: `gpt-oss-120b` on real-world quotes at **0.7879**).
   - **Gemini 3.8 Flash (`G1`) 3% gap audit:** On the 100-quote stratified synthetic run, `Gemini 3.8 Flash` scored **99.1% MPN F1**, **97.0% validity**, **90.3% PR# F1**, and **0.0% PR hallucination**. Log inspection confirmed all 3 missing quotes (`test_email_txt_0074`, `test_email_txt_0089`, `test_email_txt_0095`, subruns 94–96) failed with Kaggle's `403 PermissionDeniedError` daily cost-reservation cap (`$0.247` exceeded remaining quota). Across the **97/97 quotes that actually executed**, `Gemini 3.8 Flash` achieved **100.0% MPN F1, 100.0% Qty/Price/Amount F1, 100.0% post-hybrid validity, and 0.0% PR hallucination**.

---

## 2. Verified Benchmark Tables

### A. Synthetic Benchmark (`n=500` Full Test Split, plus `n=100` Stratified Runs)

| Contender | n | MPN F1 | Exact Match | Raw Pass | Post-Hybrid Valid (Lift) | PR# F1 | PR Halluc. | Freight Leak | Median Lat. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemini 3.8 Flash (`G1`)*** | 100 (97 exec) | **99.1%** | **97.0%** | 69.0% | 97.0% (+28.0 pp) | **90.3%** | **0.0%** | **0.0%** | 17.35s |
| **GPT-4.1-mini (`F2`, 6144 tok)** | 500 | **98.8%** | 93.2% | 74.2% | **100.0%** (+25.8 pp) | 66.4% | 34.2% | 0.0% | 6.73s |
| **gpt-oss-120b (`F3`, 6144 tok)** | 500 | 97.5% | 93.4% | **79.0%** | 99.6% (+20.6 pp) | 62.2% | 8.1% | 0.0% | **1.83s** |
| **Llama-3.3-70B (`F4`, 6144 tok)** | 500 | 88.8% | 85.0% | 66.2% | 87.4% (+21.2 pp) | 66.2% | 11.8% | 0.0% | 11.94s |
| **Docling Heuristics (`A`)** | 500 | 80.9% | 60.4% | 35.8% | 89.2% (+53.4 pp) | 86.8% | 21.1% | 1.1% | **0.95s** |
| *GPT-4.1-mini (`max2500` ablation)* | 500 | 74.2% | 78.0% | 61.6% | 84.0% (+22.4 pp) | 54.0% | 23.0% | 0.0% | 6.73s |
| *Llama-3.3-70B (`max2500` ablation)* | 500 | 69.0% | 73.8% | 56.6% | 75.8% (+19.2 pp) | 51.6% | 9.3% | 0.0% | 11.93s |
| **Qwen2.5-VL-7B (`D`, 2048 cap)** | 500 | 61.9% | 54.0% | 25.0% | 77.4% (+52.4 pp) | 40.2% | 46.6% | 6.3% | 26.84s |
| **Docling + Qwen2.5-7B (`B`, 2048 cap)** | 500 | 60.3% | 58.8% | 35.4% | 77.4% (+42.0 pp) | 48.0% | 24.8% | 1.4% | 89.85s |
| **Phi-4-multimodal** (var subset) | 100 | 41.3% | 19.0% | 8.0% | 72.0% (+64.0 pp) | 23.4% | 48.5% | 8.0% | 55.83s |
| **Azure Doc Intelligence (`F1`)** | 500 | 35.5% | 1.0% | 38.4% | 58.0% (+19.6 pp) | 24.2% | 0.0% | 53.9% | 4.52s |

*\*`Gemini 3.8 Flash` executed 97/100 quotes (100.0% on all 97 executed); 3 `email_txt` quotes errored on Kaggle's daily quota reservation limit.*

### B. Real-World Distributor Benchmark (`n=35` Complete Runs)

| Contender | Overall MPN F1 | Scanned PDF F1 | Post-Hybrid Valid | PR# F1 | PR Halluc. | Split Acc. | Median Lat. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-4-Scout-17B-16E** (Cloudflare) | **95.2%** | **80.9%** | 97.1% | 65.3% | 33.3% | 100.0% | 21.15s |
| **GPT-4.1-mini Vision** (Azure) | **92.0%** | **69.8%** | 97.1% | **88.8%** | **0.0%** | 100.0% | 4.55s |
| **Llama-3.3-70B** (Azure) | 88.8% | 24.1% | 88.6% | 84.9% | 0.0% | 100.0% | 15.05s |
| **GPT-4.1-mini Text** (Azure) | 83.8% | 46.7% | 97.1% | 81.9% | 3.3% | 50.0% | 4.23s |
| **gpt-oss-120b Text** (Azure) | 82.3% | 32.0% | 97.1% | 78.1% | **0.0%** | 100.0% | **1.53s** |
| **Qwen3.8-27B** (Cloudflare)* | 55.1% | 16.0% | 40.0% | 49.9% | 10.0% | 50.0% | 49.71s |
| **Azure Doc Intelligence (`F1`)** | 34.2% | 23.5% | 62.9% | 50.5% | 0.0% | 0.0% | 5.76s |
| **Gemma-4-26B-A4B** (Cloudflare)* | 34.2% | 8.2% | 40.0% | 33.6% | 6.7% | 0.0% | 67.49s |
| **Phi-4-multimodal Vision / Text** | 27.7% / 19.9% | 0.0% / 9.2% | 62.9% / 60.0% | 44.6% / 49.3% | 3.3% / 10.0% | 0.0% | 24.2s / 27.3s |

*\*Cloudflare `Qwen3.8-27B` (100% P / 38% R) and `Gemma-4-26B` (96.3% P / 20.8% R) show truncation/thinking-budget cutoff signatures and require raw-output auditing before citing. Kaggle `G1` real-world (`3/35` quotes) is excluded as an incomplete cutoff.*

### C. Matched Real-World Subset (`n=21` Exact Quotes Completed by `gemini-helium`)

| Contender (Matched `n=21`) | MPN F1 | Exact Match | Post-Hybrid Valid | PR# F1 | PR Halluc. | Median Lat. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **gpt-oss-120b Text** | **99.5%** | **95.2%** | 100.0% | **93.2%** | 0.0% | **1.79s** |
| **Llama-4-Scout-17B-16E** | 99.2% | 90.5% | 100.0% | 71.2% | 25.0% | 21.15s |
| **GPT-4.1-mini Text** | 99.2% | 90.5% | 100.0% | 92.8% | 0.0% | 4.48s |
| **Llama-3.3-70B** | 98.9% | 90.5% | 100.0% | 92.6% | 0.0% | 10.81s |
| **Gemini Helium** (Native PDF + Text) | 98.7% | **95.2%** | 95.2% | 88.0% | 10.0% | 18.67s |
| **GPT-4.1-mini Vision** | 98.1% | 81.0% | 100.0% | 92.3% | 0.0% | 5.45s |

### D. 3-Pass Variance Stability

| Contender & Split | Pass 1 MPN F1 | Pass 2 MPN F1 | Pass 3 MPN F1 | Spread |
| :--- | :---: | :---: | :---: | :---: |
| **GPT-4.1-mini** (Synthetic `n=100`) | 0.9960 | 0.9951 | 0.9951 | **0.0009** (100% valid all 3 passes) |
| **gpt-oss-120b** (Synthetic `n=100`) | 0.9835 | 0.9822 | 0.9968 | **0.0146** (99%–100% valid) |
| **GPT-4.1-mini** (Real-World `n=35`) | 0.8361 | 0.8376 | 0.8361 | **0.0015** (97.1% valid all 3 passes) |
| **gpt-oss-120b** (Real-World `n=35`) | 0.9087 | 0.8211 | 0.9064 | **0.0876** (97.1% valid all 3 passes) |

---

## 3. Where We Stopped (Exact Checkpoint State)

- **New Runner Script Created:** `benchmarks/free_apis/run_gemini_models.py`
  - Passed `.venv/bin/ruff check benchmarks/free_apis/run_gemini_models.py` with zero errors.
  - Configured for native `application/pdf` inline input (PDFs) + plain text (`html_xls`/`email_txt`), `thinkingLevel="low"`, `maxOutputTokens=16384`, 12.5s pacing, per-quote JSONL checkpointing, and automatic `evaluate.py` scoring.
  - Verified `GEMINI_API_KEY` in `.env` returns `HTTP 200` with live model IDs `gemini-helium`, `gemini-4-hydrogen`, and `gemini-3.8-flash` (all `outputTokenLimit=65536`).
- **Gemini Real-World Sweep Status (`benchmarks/runs/gemini_real_world/`):**
  - **`gemini-helium`:** **21 / 35 valid quotes completed and saved** in `contender_gemini_helium_predictions.jsonl`. Hit Google AI Studio Free Tier's daily quota (`429 RESOURCE_EXHAUSTED: generate_content_free_tier_requests, limit: 20`, resetting at **2:00 AM CST on 2026-12-26**). The background process was stopped cleanly and the 3 `429` error rows (`real_gov_seed_cdwg_multipage_pdf_03`, `real_gov_seed_dell_scanned_pdf_05`, `real_gov_mro_grainger_multipage_pdf_01`) were stripped so resuming picks up cleanly at quote #22 (**14 quotes remaining**, including 8 of the 9 `scanned_pdf` quotes).
  - **`gemini-4-hydrogen` & `gemini-3.8-flash`:** **0 / 35 completed** (queued behind Helium; direct 15s–30s Free Tier pings timed out under Free Tier queueing).

### Exact Resume Command (After 2:00 AM CST Reset or Tier 1 Billing Activation)

```bash
.venv/bin/python -u benchmarks/free_apis/run_gemini_models.py \
  --models gemini-helium gemini-4-hydrogen gemini-3.8-flash \
  --thinking-level low --max-tokens 16384 --min-interval 12.5
```

*(If linking Google Cloud billing via your $10/mo Google AI Pro credits for Tier 1 throughput, you can lower `--min-interval` to `0.5` and finish all remaining quotes across all 3 models in ~3–5 minutes.)*

---

## 4. Open Gaps & Next Steps

1. **Finish `gemini-helium` (14 remaining quotes) + `gemini-4-hydrogen` + `gemini-3.8-flash` on the 35-quote real-world set** (optionally patching `run_gemini_models.py` first to fail fast on daily `generate_content_free_tier_requests` `429` errors instead of retrying 6×).
2. **Score pending Tier 1 local contenders:** Pull/score `C` (`Qwen2.5-VL-3B`) and evaluate `E` (`Qwen2.5-7B QLoRA` adapter saved on Modal) with `max_new_tokens=4096+`; optionally re-run `B`/`D` on the 100 `multipage_pdf` quotes with `max_new_tokens=4096` for an unconfounded local-vs-cloud comparison.
3. **Audit Cloudflare `Gemma-4-26B` & `Qwen3.8-27B` raw outputs** to verify whether their low recall was caused by thinking-token or output-token truncation.
4. **Run Human Baseline (`H1`)** (10 timed manual spreadsheet conversions) for ACE Talk ROI framing.
5. **Sync `AI-Bus/state/symposium-state.md` in Google Drive** with all newly completed runs, then run `uv run ruff check`, `uv run pytest`, local `git commit`, and **CodeScene** (keeping `app.py` untouched and commits local).
