# %% [markdown]
# # NetSuite PO Frontier Baseline (Kaggle Community Benchmarks)
# Evaluates hosted frontier models on `bluethirty4u/netsuite-po-synthetic-bench-500`
# using Kaggle AI credits ($10/day, $100/month), reuses the repo's exact prompt and
# `OrderOutput` Pydantic schema, and emits a `predictions.jsonl` compatible with
# `evaluate.py` for apples-to-apples symposium comparisons against Contenders A–D.
#
# Run inside a Kaggle Benchmarks notebook (`kaggle.com/benchmarks/tasks/new`) with
# dataset `bluethirty4u/netsuite-po-synthetic-bench-500` attached.

# %%
import base64
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Auto-install lightweight document dependencies if missing from the Benchmarks image
_REQUIRED_PKGS = {
    "pypdfium2": "pypdfium2",
    "pypdf": "pypdf",
    "openpyxl": "openpyxl",
    "bs4": "beautifulsoup4",
    "lxml": "lxml",
}
_missing = [pkg for mod, pkg in _REQUIRED_PKGS.items() if importlib.util.find_spec(mod) is None]
if _missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

import kaggle_benchmarks as kbench  # noqa: E402
import pandas as pd  # noqa: E402
from kaggle_benchmarks.content_types import images as kb_images  # noqa: E402

# Prevent slow UI sub-run rendering across 100–500 quotes
os.environ["RENDER_SUBRUNS"] = "False"

# Locate attached dataset and make bundled `common.py`, `evaluate.py`, and `netsuite_po` importable
_CANDIDATE_ROOTS = [
    Path(os.environ.get("BENCH_DATA_DIR", "")) if os.environ.get("BENCH_DATA_DIR") else None,
    Path("/kaggle/input/netsuite-po-synthetic-bench-500"),
    Path("/kaggle/input/datasets/bluethirty4u/netsuite-po-synthetic-bench-500"),
]
DATASET_ROOT = next(
    (p for p in _CANDIDATE_ROOTS if p and (p / "data" / "test" / "manifest.jsonl").exists()),
    None,
)
if DATASET_ROOT is None:
    for match in Path("/kaggle/input").rglob("manifest.jsonl"):
        if match.parent.name == "test" and match.parent.parent.name == "data":
            DATASET_ROOT = match.parent.parent.parent
            break
if DATASET_ROOT is None:
    raise FileNotFoundError(
        "Attach dataset `bluethirty4u/netsuite-po-synthetic-bench-500` before running."
    )

if str(DATASET_ROOT) not in sys.path:
    sys.path.insert(0, str(DATASET_ROOT))

import common  # noqa: E402
import evaluate  # noqa: E402

from netsuite_po.schemas import OrderOutput  # noqa: E402

# %%
# --- Run Configuration ---
# Full 500-quote test split (set USE_VARIANCE_SUBSET = True for the 100-quote subset).
USE_VARIANCE_SUBSET = False
MAX_QUOTES: int | None = None
N_JOBS = 4
OUT_DIR = Path("/kaggle/working/kbench_frontier")
PAGE_CACHE_DIR = OUT_DIR / "page_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_JSONL_LOCK = threading.Lock()

MANIFEST_PATH = DATASET_ROOT / "data" / "test" / "manifest.jsonl"
ALL_RECORDS = common.load_jsonl(MANIFEST_PATH)

if USE_VARIANCE_SUBSET:
    variance_ids = common.load_variance_ids(DATASET_ROOT)
    SELECTED_RECORDS = [r for r in ALL_RECORDS if r["quote_id"] in variance_ids]
else:
    SELECTED_RECORDS = list(ALL_RECORDS)

if MAX_QUOTES is not None:
    SELECTED_RECORDS = SELECTED_RECORDS[:MAX_QUOTES]

EVAL_DF = pd.DataFrame(
    [
        {
            "quote_id": rec["quote_id"],
            "manifest_json": json.dumps(rec, ensure_ascii=False),
        }
        for rec in SELECTED_RECORDS
    ]
)
print(f"Loaded {len(EVAL_DF)} test quotes from {DATASET_ROOT}")


# %%
def _prerender_pdf_pages(records: list[dict[str, Any]]) -> None:
    """Pre-render PDF quotes on the main thread (PDFium is not thread-safe under n_jobs > 1)."""
    rendered_count = 0
    for rec in records:
        quote_path = DATASET_ROOT / "data" / "test" / rec["file_path"]
        if quote_path.suffix.lower() != ".pdf":
            continue
        qdir = PAGE_CACHE_DIR / rec["quote_id"]
        if qdir.exists() and any(qdir.glob("page_*.jpg")):
            continue
        qdir.mkdir(parents=True, exist_ok=True)
        pil_pages = common.render_pdf_images(quote_path, dpi=150, max_pages=6, max_side=1280)
        for idx, img in enumerate(pil_pages):
            img.save(qdir / f"page_{idx:02d}.jpg", format="JPEG", quality=85)
        rendered_count += 1
    print(f"PDF page cache ready ({rendered_count} newly rendered) at {PAGE_CACHE_DIR}")


_prerender_pdf_pages(SELECTED_RECORDS)


def _build_model_inputs(manifest_rec: dict[str, Any]) -> tuple[str, list[Any]]:
    """Build the exact repo extraction prompt plus cached page images (for PDFs) or text."""
    base_prompt = common.build_extraction_prompt(
        po_number=manifest_rec.get("po_number", ""),
        company_name=manifest_rec.get("vendor_name", ""),
    )
    quote_path = DATASET_ROOT / "data" / "test" / manifest_rec["file_path"]
    archetype = manifest_rec.get("archetype", "")

    if quote_path.suffix.lower() == ".pdf":
        qdir = PAGE_CACHE_DIR / manifest_rec["quote_id"]
        kb_pages = [
            kb_images.from_base64(
                base64.b64encode(jpg_path.read_bytes()).decode("utf-8"),
                format="jpeg",
            )
            for jpg_path in sorted(qdir.glob("page_*.jpg"))
        ]
        return base_prompt, kb_pages

    plain_text = common.extract_plain_text(quote_path, archetype)
    full_prompt = f"{base_prompt}\n\n--- SOURCE DOCUMENT ---\n{plain_text}"
    return full_prompt, []


def _score_single_quote(manifest_rec: dict[str, Any], pred_rec: dict[str, Any]) -> dict[str, Any]:
    """Run the exact evaluate.py bucket logic on a single quote for task-level scoring."""
    stats = evaluate._BucketStats()
    evaluate._update_bucket(stats, manifest_rec, pred_rec)
    summary = evaluate._summarize_bucket(stats)

    # Composite quote-level F1 across the 5 core NetSuite item fields
    field_f1s = [summary["fields"][fname]["f1"] for fname in evaluate._ITEM_FIELDS]
    mean_item_f1 = sum(field_f1s) / len(field_f1s)
    return {
        "mean_item_f1": round(mean_item_f1, 4),
        "raw_valid": summary["hybrid_ablation"]["raw_schema_pass_rate"] == 1.0,
        "hybrid_valid": summary["hybrid_ablation"]["post_hybrid_validity_rate"] == 1.0,
        "pr_hallucinated": summary["pr_hallucination_rate"] > 0.0,
        "freight_leaked": summary["freight_tax_leakage_rate"] > 0.0,
    }


# %%
@kbench.task(name="netsuite_po_single_quote", store_task=False)
def evaluate_single_quote(llm, quote_id: str, manifest_json: str) -> float:
    """Extract NetSuite PO line items and shipping cost from one synthetic quote."""
    manifest_rec = json.loads(manifest_json)
    prompt, kb_pages = _build_model_inputs(manifest_rec)

    t0 = time.perf_counter()
    if len(kb_pages) == 1:
        parsed: OrderOutput = llm.prompt(prompt, image=kb_pages[0], schema=OrderOutput)
    elif len(kb_pages) > 1:
        for page_img in kb_pages:
            kbench.user.send(page_img)
        parsed = llm.prompt(prompt, schema=OrderOutput)
    else:
        parsed = llm.prompt(prompt, schema=OrderOutput)
    latency_s = round(time.perf_counter() - t0, 3)

    raw_dict = parsed.model_dump(by_alias=True)
    pred_rec = {
        "quote_id": quote_id,
        "raw_output": raw_dict,
        "latency_s": latency_s,
    }

    # Persist to predictions.jsonl so evaluate.py produces the full symposium JSON report
    model_slug = str(getattr(llm, "name", "frontier_model")).replace("/", "__")
    pred_path = OUT_DIR / f"{model_slug}_predictions.jsonl"
    with _JSONL_LOCK:
        common.append_jsonl(pred_path, [pred_rec])

    metrics = _score_single_quote(manifest_rec, pred_rec)
    kbench.assertions.assert_true(
        metrics["hybrid_valid"],
        expectation=f"{quote_id}: output passes Pydantic + NetSuite export validation",
    )
    kbench.assertions.assert_false(
        metrics["pr_hallucinated"],
        expectation=f"{quote_id}: no PR # hallucinated on blank-PR quote",
    )
    kbench.assertions.assert_false(
        metrics["freight_leaked"],
        expectation=f"{quote_id}: no freight/tax/handling lines leaked into line items",
    )
    return float(metrics["mean_item_f1"])


# %%
@kbench.task(name="netsuite_po_extraction_bench")
def netsuite_po_benchmark(llm) -> float:
    """Evaluate NetSuite PO extraction mean item F1 across synthetic vendor quotes."""
    with kbench.client.enable_cache():
        runs = evaluate_single_quote.evaluate(
            llm=[llm],
            evaluation_data=EVAL_DF,
            n_jobs=N_JOBS,
            on_failure="continue",
            max_attempts=1,
        )

    if len(runs.completed_runs) == 0:
        kbench.assertions.assert_fail("Zero quotes completed; check Daily AI Quota or model name.")
        return 0.0

    completed_df = runs.completed_runs.as_dataframe()
    mean_f1 = float(completed_df["result"].mean())
    print(
        f"Completed: {len(runs.completed_runs)}/{len(EVAL_DF)} | "
        f"Errored: {len(runs.errored_runs)} | Mean Item F1: {mean_f1:.4f}"
    )
    return mean_f1


# %%
# Top-level execution (Kaggle Benchmarks requires top-level calls—no `if __name__ == "__main__":`)
# Inspect available hosted models in your Kaggle Benchmarks session with:
#   print(list(kbench.llms.keys()))
model_slug = str(getattr(kbench.llm, "name", "frontier_model")).replace("/", "__")
pred_jsonl = OUT_DIR / f"{model_slug}_predictions.jsonl"
if pred_jsonl.exists():
    pred_jsonl.unlink()

run = netsuite_po_benchmark.run(kbench.llm)

# Run the exact repo evaluate.py harness over the saved JSONL for full symposium metrics
if pred_jsonl.exists():
    subset_manifest = OUT_DIR / "selected_manifest.jsonl"
    subset_manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in SELECTED_RECORDS) + "\n",
        encoding="utf-8",
    )
    report = common.run_evaluate_script(
        dataset_root=DATASET_ROOT,
        manifest_path=subset_manifest,
        pred_path=pred_jsonl,
        out_json=OUT_DIR / f"{model_slug}_eval_report.json",
    )
    print(json.dumps(report["overall"], indent=2))
