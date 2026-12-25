"""Shared utilities for NetSuite PO Kaggle benchmark kernels."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

JSON_SCHEMA_SPEC = """
Output ONLY a valid JSON object matching this exact schema (no markdown fences, no commentary):
{
  "shipping_cost": 0.0,
  "items": [
    {
      "Line Item": "1",
      "Customer/Project": "",
      "Custom WBS Task": "",
      "PO": "",
      "PR #": "",
      "Manufacturer Part Number": "PART-123",
      "Item Description": "Item description",
      "Qty": 1.0,
      "Cost Price": 10.0,
      "Amount": 10.0,
      "Confidence Score": 0.95
    }
  ]
}
If no shipping cost is present, set "shipping_cost" to null.
""".strip()


def resolve_dataset_root() -> Path:
    """Locate the benchmark dataset root containing data/test/manifest.jsonl."""
    env_dir = os.environ.get("BENCH_DATA_DIR")
    if env_dir and (Path(env_dir) / "data" / "test" / "manifest.jsonl").exists():
        return Path(env_dir)

    candidates = [
        Path("/kaggle/input/netsuite-po-synthetic-bench-500"),
        Path("/kaggle/input/datasets/bluethirty4u/netsuite-po-synthetic-bench-500"),
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent,
    ]
    for cand in candidates:
        if (cand / "data" / "test" / "manifest.jsonl").exists():
            return cand

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for match in kaggle_input.rglob("manifest.jsonl"):
            if match.parent.name == "test" and match.parent.parent.name == "data":
                return match.parent.parent.parent

    raise FileNotFoundError("Could not locate dataset root containing data/test/manifest.jsonl")


def build_extraction_prompt(
    *,
    po_number: str = "",
    custom_instructions: str = "",
    company_name: str = "",
) -> str:
    """Mirror netsuite_po.gemini_client.build_extraction_prompt with explicit JSON schema."""
    instructions_list = [
        "Exclude any freight, shipping, tax, handling, or non-item charge lines from the line items list.",
        "Ensure Manufacturer Part Number is used (NOT vendor part numbers).",
        "Exclude 'Form' and 'Vendor' columns.",
    ]
    if custom_instructions.strip():
        instructions_list.append(custom_instructions.strip())

    full_custom = "\n".join(f"- {inst}" for inst in instructions_list)
    po_instruction = (
        f"- PO Number to use for all items: {po_number.strip()}"
        if po_number.strip()
        else "- PO Number: Leave blank unless explicitly found in the document."
    )
    company_example = f' (e.g., "{company_name.strip()}")' if company_name.strip() else ""

    rules_block = f"""
You are a data extraction assistant for NetSuite imports.
Extract line items and shipping cost from the provided document/text and output structured data.

Context & Rules:
{po_instruction}
- Custom Instructions:
{full_custom}

CRITICAL EXTRACTION RULES:
1. TABLE EXCLUSIONS: Always exclude tax, freight, shipping, and handling charge lines from the line items array.
2. SHIPPING EXTRACTION: Extract the separate shipping/freight cost amount (if present) as a float into "shipping_cost". If no shipping cost is present, set "shipping_cost" to null.
3. PR # VERBATIM PRESERVATION & NO GUESSING:
   - Extract and retain the FULL string present in the PR / Job / Order reference line word-for-word.
   - DO NOT strip out or discard job names, room descriptions, notes, numbers, or prefixes/suffixes.
   - NEVER infer, guess, or reverse-engineer a PR # based on the Company Name{company_example} or the mapping rules. If no explicit Job, Quote, or PR number is written on the line items or header for a project, you MUST leave the PR # field empty.
4. MATH EVALUATION RULE: ONLY if the 'Qty', 'Cost Price', or 'Amount' fields contain a mathematical expression (e.g., `=10+20`), evaluate it and output the calculated numerical value. DO NOT evaluate math expressions if they appear in 'Manufacturer Part Number', 'Item Description', or any other text fields.
5. CONFIDENCE SCORING: Evaluate how certain you are of the extraction for each row. Provide a "Confidence Score" between 0.0 and 1.0. Assign a score below 0.8 if the item data was difficult to parse, blurry, ambiguous, or required guesswork.
6. EXHAUSTIVE EXTRACTION: You MUST process and extract every single valid line item from the provided text. Do not stop early, do not skip lines, and do not summarize. You must continue extracting items until the very end of the provided order text.
7. CONSOLIDATE SPLIT SHIPMENTS: If the exact same item appears multiple times because it was split into multiple shipments at different times (e.g., identical 'Line Item' number and 'Manufacturer Part Number' with matching 'Cost Price' and 'PR #'), combine them into a single line item and sum their 'Qty' and 'Amount'.
""".strip()
    return f"{rules_block}\n\n{JSON_SCHEMA_SPEC}"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from a file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def load_variance_ids(dataset_root: Path) -> set[str]:
    """Load the 100-quote variance subset IDs from either supported location."""
    for rel in ("data/test/variance_subset_ids.json", "data/variance_subset_ids.json"):
        path = dataset_root / rel
        if path.exists():
            return set(json.loads(path.read_text(encoding="utf-8")))
    raise FileNotFoundError("Could not locate variance_subset_ids.json in dataset root")


def load_checkpoint_ids(path: Path) -> set[str]:
    """Return quote_ids already persisted in a checkpoint JSONL file."""
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if "quote_id" in rec:
                done.add(str(rec["quote_id"]))
    return done


def append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Append JSON records to a JSONL file and flush to disk."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def merge_shard_files(shard_paths: list[Path], out_path: Path) -> int:
    """Merge GPU shard JSONL files into a deduplicated final JSONL file."""
    merged: dict[str, dict[str, Any]] = {}
    for shard in shard_paths:
        if not shard.exists():
            continue
        for rec in load_jsonl(shard):
            qid = str(rec.get("quote_id", ""))
            if qid:
                merged[qid] = rec
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for qid in sorted(merged):
            fh.write(json.dumps(merged[qid], ensure_ascii=False) + "\n")
    return len(merged)


def parse_model_json(raw_text: str) -> dict[str, Any] | str:
    """Extract the outermost JSON object from LLM text, returning raw_text on failure."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    candidate = fence.group(1) if fence else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        snippet = candidate[start : end + 1]
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return raw_text


def _read_xlsx_text(path: Path) -> str:
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=False)
    lines: list[str] = []
    for sheet in wb.worksheets:
        lines.append(f"=== Sheet: {sheet.title} ===")
        for row in sheet.iter_rows(values_only=True):
            vals = ["" if v is None else str(v) for v in row]
            if any(v.strip() for v in vals):
                lines.append("\t".join(vals))
    return "\n".join(lines)


def _read_html_xls_text(path: Path) -> str:
    from bs4 import BeautifulSoup

    raw = path.read_text(encoding="utf-8", errors="replace")
    if "<table" not in raw.lower():
        return raw
    soup = BeautifulSoup(raw, "lxml")
    lines: list[str] = []
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        if any(cells):
            lines.append("\t".join(cells))
    return "\n".join(lines) if lines else soup.get_text("\n", strip=True)


def _read_pdf_pypdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(parts).strip()


def extract_plain_text(quote_path: Path, archetype: str) -> str:
    """Extract raw text from txt, xlsx, html-xls, or pdf without OCR."""
    suffix = quote_path.suffix.lower()
    if archetype == "email_txt" or suffix == ".txt":
        return quote_path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".xlsx":
        return _read_xlsx_text(quote_path)
    if suffix in {".xls", ".html", ".htm"}:
        return _read_html_xls_text(quote_path)
    return _read_pdf_pypdf(quote_path)


def render_pdf_images(
    quote_path: Path,
    *,
    dpi: int = 150,
    max_pages: int = 6,
    max_side: int = 1280,
) -> list[Any]:
    """Rasterize PDF pages with pypdfium2 and cap dimensions for T4 VRAM safety."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(quote_path))
    scale = dpi / 72.0
    images: list[Any] = []
    count = min(len(pdf), max_pages)
    for idx in range(count):
        page = pdf[idx]
        pil_img = page.render(scale=scale).to_pil().convert("RGB")
        if max(pil_img.size) > max_side:
            pil_img.thumbnail((max_side, max_side))
        images.append(pil_img)
    pdf.close()
    return images


def _spawn_gpu_worker(
    gpu_id: int,
    worker_fn: Callable[..., None],
    args: tuple[Any, ...],
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    worker_fn(gpu_id, *args)


def run_data_parallel(
    worker_fn: Callable[..., None],
    shard_args_list: list[tuple[Any, ...]],
) -> None:
    """Run shard workers in parallel across available GPUs (even/odd split for T4 x2)."""
    if len(shard_args_list) == 1:
        worker_fn(0, *shard_args_list[0])
        return

    ctx = mp.get_context("spawn")
    procs: list[mp.Process] = []
    for gpu_id, args in enumerate(shard_args_list):
        proc = ctx.Process(target=_spawn_gpu_worker, args=(gpu_id, worker_fn, args))
        proc.start()
        procs.append(proc)

    failed: list[int] = []
    for gpu_id, proc in enumerate(procs):
        proc.join()
        if proc.exitcode != 0:
            failed.append(gpu_id)
    if failed:
        raise RuntimeError(f"GPU worker(s) failed with non-zero exit code: {failed}")


def run_evaluate_script(
    dataset_root: Path,
    manifest_path: Path,
    pred_path: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Invoke bundled evaluate.py against a predictions JSONL file."""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{dataset_root}:{existing_pp}" if existing_pp else str(dataset_root)
    cmd = [
        sys.executable,
        str(dataset_root / "evaluate.py"),
        "--manifest",
        str(manifest_path),
        "--predictions",
        str(pred_path),
        "--output-json",
        str(out_json),
    ]
    subprocess.run(cmd, check=True, env=env)
    return json.loads(out_json.read_text(encoding="utf-8"))
