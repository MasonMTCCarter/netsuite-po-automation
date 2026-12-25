"""Kaggle Kernel 1 (GPU T4 x2): Contender A (Docling heuristics) + Contender B (Docling -> Qwen2.5-7B-Instruct)."""

from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CHECKPOINT_EVERY = 25
WORK_DIR = Path(os.environ.get("KAGGLE_WORK_DIR", "/kaggle/working"))
DOC_CACHE_DIR = Path("/tmp/docling_cache")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

_FREIGHT_RE = re.compile(
    r"\b(?:freight|shipping|sales\s+tax|handling|processing\s+charge|recycling\s+fee|delivery\s+charge)\b",
    re.IGNORECASE,
)
_SHIP_LINE_RE = re.compile(
    r"(?:freight|shipping|delivery\s+charge|s&h)[^0-9\n]{0,30}\$?\s*([0-9][0-9,]*\.[0-9]{2})",
    re.IGNORECASE,
)
_NUM_CLEAN_RE = re.compile(r"[^0-9.\-]")
_MPN_RE = re.compile(r"^[A-Z]{2,4}-[0-9A-Z\-]{3,}$")


def _install_dependencies() -> None:
    pkgs = [
        "docling",
        "bitsandbytes",
        "accelerate",
        "transformers>=4.46.0",
        "pypdfium2",
        "pypdf",
        "openpyxl",
        "beautifulsoup4",
        "lxml",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _locate_dataset_root() -> Path:
    env_dir = os.environ.get("BENCH_DATA_DIR")
    if env_dir and (Path(env_dir) / "common.py").exists():
        return Path(env_dir)
    for cand in (
        Path("/kaggle/input/netsuite-po-synthetic-bench-500"),
        Path("/kaggle/input/datasets/bluethirty4u/netsuite-po-synthetic-bench-500"),
    ):
        if (cand / "common.py").exists():
            return cand
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for match in kaggle_input.rglob("common.py"):
            return match.parent
    raise FileNotFoundError("Could not locate dataset root containing common.py")


def _parse_float(raw: str) -> float | None:
    cleaned = _NUM_CLEAN_RE.sub("", raw.strip())
    if not cleaned or cleaned in {"-", "."}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _extract_shipping_cost(text: str) -> float | None:
    for line in text.splitlines():
        match = _SHIP_LINE_RE.search(line)
        if match:
            val = _parse_float(match.group(1))
            if val is not None:
                return round(val, 2)
    return None


def _split_table_row(line: str) -> list[str]:
    if "|" in line:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and not all(set(c) <= {"-", ":", " "} for c in cells):
            return cells
    if "\t" in line:
        cells = [c.strip() for c in line.split("\t")]
        if len(cells) >= 4:
            return cells
    return []


def _map_header_indices(cells: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for idx, cell in enumerate(cells):
        low = cell.lower()
        if "line" in low and "line" not in mapping:
            mapping["line"] = idx
        elif ("pr" in low or "job" in low) and "price" not in low and "pr" not in mapping:
            mapping["pr"] = idx
        elif ("part" in low or "mpn" in low or "sku" in low) and "mpn" not in mapping:
            mapping["mpn"] = idx
        elif "desc" in low and "desc" not in mapping:
            mapping["desc"] = idx
        elif ("qty" in low or "quant" in low) and "qty" not in mapping:
            mapping["qty"] = idx
        elif ("unit" in low or "cost" in low or "price" in low) and "cost" not in mapping:
            mapping["cost"] = idx
        elif ("ext" in low or "amount" in low or "total" in low) and "amount" not in mapping:
            mapping["amount"] = idx
    return mapping


def _build_item_from_cells(
    cells: list[str],
    header_map: dict[str, int],
    po_number: str,
    fallback_idx: int,
) -> dict[str, Any] | None:
    row_text = " ".join(cells)
    if _FREIGHT_RE.search(row_text):
        return None

    def _cell(key: str, default: str = "") -> str:
        idx = header_map.get(key)
        return cells[idx].strip() if idx is not None and idx < len(cells) else default

    mpn = _cell("mpn")
    if not mpn:
        mpn = next((c for c in cells if _MPN_RE.match(c.strip())), "")
    qty = _parse_float(_cell("qty"))
    cost = _parse_float(_cell("cost"))
    amount = _parse_float(_cell("amount"))
    if not mpn or (qty is None and cost is None and amount is None):
        return None

    qty_val = qty if qty is not None else 1.0
    cost_val = cost if cost is not None else (round(amount / qty_val, 2) if amount and qty_val else 0.0)
    amt_val = amount if amount is not None else round(qty_val * cost_val, 2)
    return {
        "Line Item": _cell("line", str(fallback_idx)),
        "Customer/Project": "",
        "Custom WBS Task": "",
        "PO": po_number,
        "PR #": _cell("pr"),
        "Manufacturer Part Number": mpn,
        "Item Description": _cell("desc"),
        "Qty": qty_val,
        "Cost Price": cost_val,
        "Amount": amt_val,
        "Confidence Score": 0.75,
    }


def heuristic_parse_markdown(text: str, po_number: str) -> dict[str, Any]:
    """Deterministically extract NetSuite items and shipping cost from Markdown/TSV tables."""
    items: list[dict[str, Any]] = []
    header_map: dict[str, int] = {}
    for line in text.splitlines():
        cells = _split_table_row(line)
        if not cells:
            continue
        candidate_map = _map_header_indices(cells)
        if len(candidate_map) >= 3 and ("mpn" in candidate_map or "qty" in candidate_map):
            header_map = candidate_map
            continue
        if header_map:
            item = _build_item_from_cells(cells, header_map, po_number, len(items) + 1)
            if item is not None:
                items.append(item)
    return {"shipping_cost": _extract_shipping_cost(text), "items": items}


def _convert_with_docling(converter: Any, quote_path: Path, archetype: str, common: Any) -> str:
    if quote_path.suffix.lower() != ".pdf":
        return common.extract_plain_text(quote_path, archetype)
    try:
        result = converter.convert(str(quote_path))
        md = result.document.export_to_markdown()
        if md and md.strip():
            return md
    except Exception as exc:
        print(f"[Contender A] Docling fallback for {quote_path.name}: {exc}", flush=True)
    return common.extract_plain_text(quote_path, archetype)


def _contender_a_subprocess(dataset_root_str: str, test_records: list[dict[str, Any]]) -> None:
    """Run Docling in a child process so the OS reclaims 100% of GPU 0 VRAM on exit."""
    dataset_root = Path(dataset_root_str)
    sys.path.insert(0, str(dataset_root))
    import common
    from docling.document_converter import DocumentConverter

    DOC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = WORK_DIR / "contender_a_docling_predictions.jsonl"
    done_ids = common.load_checkpoint_ids(out_path)
    converter = DocumentConverter()
    buf: list[dict[str, Any]] = []

    for idx, rec in enumerate(test_records, start=1):
        qid = rec["quote_id"]
        cache_file = DOC_CACHE_DIR / f"{qid}.md"
        if qid in done_ids and cache_file.exists():
            continue
        t0 = time.perf_counter()
        quote_path = dataset_root / "data" / "test" / rec["file_path"]
        doc_text = _convert_with_docling(converter, quote_path, rec["archetype"], common)
        cache_file.write_text(doc_text, encoding="utf-8")
        if qid not in done_ids:
            parsed = heuristic_parse_markdown(doc_text, rec.get("po_number", ""))
            buf.append({
                "quote_id": qid,
                "contender": "contender_a_docling_heuristics",
                "latency_s": round(time.perf_counter() - t0, 4),
                "raw_output": parsed,
            })
        if len(buf) >= CHECKPOINT_EVERY:
            common.append_jsonl(out_path, buf)
            buf.clear()
            print(f"[Contender A] Checkpointed {idx}/{len(test_records)}", flush=True)

    common.append_jsonl(out_path, buf)


def run_contender_a(dataset_root: Path, test_records: list[dict[str, Any]]) -> Path:
    """Isolate Docling in a spawned subprocess to guarantee zero residual VRAM on GPU 0."""
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_contender_a_subprocess, args=(str(dataset_root), test_records))
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"Contender A subprocess failed with exit code {proc.exitcode}")
    return WORK_DIR / "contender_a_docling_predictions.jsonl"


def _load_qwen_text_model() -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()
    return model, tokenizer


def _generate_qwen_json(
    model: Any,
    tokenizer: Any,
    prompt: str,
    doc_text: str,
    *,
    temperature: float = 0.0,
) -> str:
    import torch

    truncated = doc_text[:18_000]
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Extract the NetSuite purchase order JSON:\n\n{truncated}"},
    ]
    chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(chat_text, return_tensors="pt").to(model.device)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": 2048,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True))


def _infer_qwen_record(
    model: Any,
    tokenizer: Any,
    dataset_root: Path,
    rec: dict[str, Any],
    temperature: float,
    tag: str,
    common: Any,
) -> dict[str, Any]:
    import torch

    t0 = time.perf_counter()
    qid = rec["quote_id"]
    cache_file = DOC_CACHE_DIR / f"{qid}.md"
    if cache_file.exists():
        doc_text = cache_file.read_text(encoding="utf-8", errors="replace")
    else:
        qpath = dataset_root / "data" / "test" / rec["file_path"]
        doc_text = common.extract_plain_text(qpath, rec["archetype"])
    prompt = common.build_extraction_prompt(po_number=rec.get("po_number", ""))
    try:
        raw_text = _generate_qwen_json(model, tokenizer, prompt, doc_text, temperature=temperature)
        payload: Any = common.parse_model_json(raw_text)
    except Exception as exc:
        gc.collect()
        torch.cuda.empty_cache()
        payload = f"ERROR: {exc}"
    return {
        "quote_id": qid,
        "contender": tag,
        "latency_s": round(time.perf_counter() - t0, 4),
        "raw_output": payload,
    }


def _contender_b_worker(
    gpu_id: int,
    dataset_root_str: str,
    shard_records: list[dict[str, Any]],
    shard_out_str: str,
    temperature: float,
    tag: str,
) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    dataset_root = Path(dataset_root_str)
    sys.path.insert(0, str(dataset_root))
    import common
    import torch

    shard_out = Path(shard_out_str)
    done_ids = common.load_checkpoint_ids(shard_out)
    pending = [r for r in shard_records if r["quote_id"] not in done_ids]
    if not pending:
        return

    model, tokenizer = _load_qwen_text_model()
    buf: list[dict[str, Any]] = []
    for idx, rec in enumerate(pending, start=1):
        buf.append(_infer_qwen_record(model, tokenizer, dataset_root, rec, temperature, tag, common))
        if len(buf) >= CHECKPOINT_EVERY:
            common.append_jsonl(shard_out, buf)
            buf.clear()
            torch.cuda.empty_cache()
            print(f"[GPU {gpu_id} {tag}] {idx}/{len(pending)}", flush=True)

    common.append_jsonl(shard_out, buf)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _run_sharded_qwen(
    dataset_root: Path,
    records: list[dict[str, Any]],
    out_path: Path,
    *,
    temperature: float,
    tag: str,
    common: Any,
) -> Path:
    import torch

    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    shards = [records[i::n_gpus] for i in range(n_gpus)]
    shard_paths = [WORK_DIR / f"_{tag}_gpu{i}.jsonl" for i in range(n_gpus)]
    args_list = [
        (str(dataset_root), shards[i], str(shard_paths[i]), temperature, tag)
        for i in range(n_gpus)
    ]
    common.run_data_parallel(_contender_b_worker, args_list)
    common.merge_shard_files(shard_paths, out_path)
    return out_path


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _install_dependencies()
    dataset_root = _locate_dataset_root()
    sys.path.insert(0, str(dataset_root))
    import common

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_root / "data" / "test" / "manifest.jsonl"
    test_records = common.load_jsonl(manifest_path)
    variance_ids = common.load_variance_ids(dataset_root)
    variance_records = [r for r in test_records if r["quote_id"] in variance_ids]

    pred_a = run_contender_a(dataset_root, test_records)
    pred_b = _run_sharded_qwen(
        dataset_root,
        test_records,
        WORK_DIR / "contender_b_qwen7b_predictions.jsonl",
        temperature=0.0,
        tag="contender_b_docling_qwen7b",
        common=common,
    )
    for pass_idx in (1, 2, 3):
        _run_sharded_qwen(
            dataset_root,
            variance_records,
            WORK_DIR / f"contender_b_qwen7b_variance_pass_{pass_idx}.jsonl",
            temperature=0.1,
            tag=f"contender_b_var_p{pass_idx}",
            common=common,
        )

    summary = {
        "contender_a": common.run_evaluate_script(
            dataset_root, manifest_path, pred_a, WORK_DIR / "contender_a_eval.json"
        ),
        "contender_b": common.run_evaluate_script(
            dataset_root, manifest_path, pred_b, WORK_DIR / "contender_b_eval.json"
        ),
    }
    (WORK_DIR / "kernel1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Kernel 1 completed successfully.", flush=True)


if __name__ == "__main__":
    main()
