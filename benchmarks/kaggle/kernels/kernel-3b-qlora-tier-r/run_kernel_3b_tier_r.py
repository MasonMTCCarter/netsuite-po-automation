"""Kaggle Kernel 3b (GPU T4 x2): Parallel Tier-R (n=35) transfer eval for Contender E (QLoRA) and Contender B (Zero-Shot)."""

from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CHECKPOINT_EVERY = 5
WORK_DIR = Path(os.environ.get("KAGGLE_WORK_DIR", "/kaggle/working"))
TEXT_CACHE_DIR = Path("/tmp/tier_r_text_cache")
BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def _install_dependencies() -> None:
    pkgs = [
        "peft>=0.13.0",
        "bitsandbytes",
        "accelerate",
        "transformers>=4.46.0",
        "pypdf",
        "pypdfium2",
        "rapidocr-onnxruntime",
        "openpyxl",
        "beautifulsoup4",
        "lxml",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _find_in_kaggle_input(filename: str, preferred_dirs: tuple[Path, ...], hint: str = "") -> Path:
    for cand in preferred_dirs:
        if (cand / filename).exists():
            return cand
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        matches = sorted(kaggle_input.rglob(filename))
        for match in matches:
            if not hint or hint in str(match):
                return match.parent
        if matches:
            return matches[0].parent
    raise FileNotFoundError(f"Could not locate {filename} (hint={hint!r}) under /kaggle/input")


def _locate_code_root() -> Path:
    env_dir = os.environ.get("BENCH_DATA_DIR")
    if env_dir and (Path(env_dir) / "common.py").exists():
        return Path(env_dir)
    return _find_in_kaggle_input(
        "common.py",
        (
            Path("/kaggle/input/netsuite-po-synthetic-bench-500"),
            Path("/kaggle/input/datasets/bluethirty4u/netsuite-po-synthetic-bench-500"),
        ),
        hint="synthetic-bench-500",
    )


def _locate_tier_r_manifest() -> Path:
    env_manifest = os.environ.get("TIER_R_MANIFEST")
    if env_manifest and Path(env_manifest).exists():
        return Path(env_manifest)
    parent = _find_in_kaggle_input(
        "manifest.jsonl",
        (
            Path("/kaggle/input/netsuite-po-real-world-bench-35"),
            Path("/kaggle/input/netsuite-po-real-world-bench-35/data/real_world"),
            Path("/kaggle/input/datasets/bluethirty4u/netsuite-po-real-world-bench-35"),
            Path("/kaggle/input/datasets/bluethirty4u/netsuite-po-real-world-bench-35/data/real_world"),
        ),
        hint="real-world",
    )
    return parent / "manifest.jsonl"


def _locate_pretrained_adapter() -> Path:
    env_dir = os.environ.get("LORA_ADAPTER_DIR")
    if env_dir and (Path(env_dir) / "adapter_model.safetensors").exists():
        return Path(env_dir)
    return _find_in_kaggle_input(
        "adapter_model.safetensors",
        (
            Path("/kaggle/input/netsuite-po-contender-e-lora-adapter"),
            Path("/kaggle/input/datasets/bluethirty4u/netsuite-po-contender-e-lora-adapter"),
        ),
        hint="lora-adapter",
    )


def _ocr_pdf_pages(quote_path: Path, ocr_engine: Any, common: Any) -> str:
    import numpy as np

    images = common.render_pdf_images(quote_path, dpi=150, max_pages=6, max_side=1600)
    page_texts: list[str] = []
    for img in images:
        result, _ = ocr_engine(np.array(img))
        if result:
            page_texts.append("\n".join(line[1] for line in result if len(line) >= 2))
    return "\n\n".join(page_texts).strip()


def _extract_quote_text(
    quote_path: Path,
    archetype: str,
    ocr_engine: Any,
    common: Any,
) -> str:
    text = common.extract_plain_text(quote_path, archetype)
    if archetype == "scanned_pdf" or (quote_path.suffix.lower() == ".pdf" and len(text.strip()) < 40):
        ocr_text = _ocr_pdf_pages(quote_path, ocr_engine, common)
        if ocr_text:
            return ocr_text
    return text


def _build_text_cache(
    manifest_dir: Path,
    records: list[dict[str, Any]],
    common: Any,
) -> None:
    from rapidocr_onnxruntime import RapidOCR

    TEXT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ocr_engine = RapidOCR()
    for idx, rec in enumerate(records, start=1):
        qid = rec["quote_id"]
        cache_file = TEXT_CACHE_DIR / f"{qid}.txt"
        if cache_file.exists():
            continue
        qpath = manifest_dir / rec["file_path"]
        doc_text = _extract_quote_text(qpath, rec["archetype"], ocr_engine, common)
        cache_file.write_text(doc_text, encoding="utf-8")
        if idx % 10 == 0 or idx == len(records):
            print(f"[Cache Tier-R] Extracted {idx}/{len(records)}", flush=True)


def _load_model_and_tokenizer(adapter_dir_str: str | None) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok_src = adapter_dir_str if adapter_dir_str else BASE_MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
    if adapter_dir_str:
        from peft import PeftModel

        model: Any = PeftModel.from_pretrained(base_model, adapter_dir_str)
    else:
        model = base_model
    model.eval()
    return model, tokenizer


def _infer_record(
    model: Any,
    tokenizer: Any,
    rec: dict[str, Any],
    contender_tag: str,
    common: Any,
) -> dict[str, Any]:
    import torch

    t0 = time.perf_counter()
    qid = rec["quote_id"]
    doc_text = (TEXT_CACHE_DIR / f"{qid}.txt").read_text(encoding="utf-8", errors="replace")[:18_000]
    prompt = common.build_extraction_prompt(
        po_number=rec.get("po_number", ""),
        company_name=rec.get("vendor_name", ""),
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Extract the NetSuite purchase order JSON:\n\n{doc_text}"},
    ]
    chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    try:
        inputs = tokenizer(chat_text, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=4096,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_text = str(tokenizer.decode(new_tokens, skip_special_tokens=True))
        payload: Any = common.parse_model_json(raw_text)
    except Exception as exc:
        gc.collect()
        torch.cuda.empty_cache()
        payload = f"ERROR: {exc}"
    return {
        "quote_id": qid,
        "contender": contender_tag,
        "latency_s": round(time.perf_counter() - t0, 4),
        "raw_output": payload,
    }


def _eval_contender_worker(
    gpu_id: int,
    code_root_str: str,
    adapter_dir_str: str | None,
    records: list[dict[str, Any]],
    out_path_str: str,
    contender_tag: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, code_root_str)
    import common
    import torch

    out_path = Path(out_path_str)
    done_ids = common.load_checkpoint_ids(out_path)
    pending = [r for r in records if r["quote_id"] not in done_ids]
    if not pending:
        print(f"[GPU {gpu_id} {contender_tag}] All {len(records)} quotes already done.", flush=True)
        return

    print(f"[GPU {gpu_id} {contender_tag}] Loading model (adapter={bool(adapter_dir_str)})...", flush=True)
    model, tokenizer = _load_model_and_tokenizer(adapter_dir_str)
    buf: list[dict[str, Any]] = []
    for idx, rec in enumerate(pending, start=1):
        buf.append(_infer_record(model, tokenizer, rec, contender_tag, common))
        if len(buf) >= CHECKPOINT_EVERY:
            common.append_jsonl(out_path, buf)
            buf.clear()
            torch.cuda.empty_cache()
            print(f"[GPU {gpu_id} {contender_tag}] {idx}/{len(pending)}", flush=True)

    common.append_jsonl(out_path, buf)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[GPU {gpu_id} {contender_tag}] Finished {len(pending)} quotes.", flush=True)


def _run_workers(jobs: list[tuple[Any, ...]], n_gpus: int) -> None:
    ctx = mp.get_context("spawn")
    if n_gpus >= 2:
        procs = [ctx.Process(target=_eval_contender_worker, args=job) for job in jobs]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join()
        failed = [p.exitcode for p in procs if p.exitcode != 0]
        if failed:
            raise RuntimeError(f"One or more GPU workers failed with exit codes: {failed}")
        return

    for job in jobs:
        proc = ctx.Process(target=_eval_contender_worker, args=(0, *job[1:]))
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Worker failed with exit code {proc.exitcode}")


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _install_dependencies()
    code_root = _locate_code_root()
    sys.path.insert(0, str(code_root))
    import common
    import torch

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tier_r_manifest = _locate_tier_r_manifest()
    adapter_dir = _locate_pretrained_adapter()
    records = common.load_jsonl(tier_r_manifest)
    print(
        f"[K3b] Tier-R manifest={tier_r_manifest} ({len(records)} quotes), adapter={adapter_dir}",
        flush=True,
    )

    _build_text_cache(tier_r_manifest.parent, records, common)

    pred_e = WORK_DIR / "contender_e_qlora_tier_r_predictions.jsonl"
    pred_b = WORK_DIR / "contender_b_qwen7b_tier_r_predictions.jsonl"
    jobs = [
        (0, str(code_root), str(adapter_dir), records, str(pred_e), "contender_e_qwen7b_qlora"),
        (1, str(code_root), None, records, str(pred_b), "contender_b_qwen7b_zeroshot_4096"),
    ]
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[K3b] Launching E (GPU 0) + B (GPU 1) with n_gpus={n_gpus}", flush=True)
    _run_workers(jobs, n_gpus)

    summary = {
        "contender_e_tier_r": common.run_evaluate_script(
            code_root, tier_r_manifest, pred_e, WORK_DIR / "contender_e_qlora_tier_r_eval.json"
        ),
        "contender_b_tier_r": common.run_evaluate_script(
            code_root, tier_r_manifest, pred_b, WORK_DIR / "contender_b_qwen7b_tier_r_eval.json"
        ),
    }
    (WORK_DIR / "tier_r_transfer_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Kernel 3b Tier-R transfer completed successfully.", flush=True)


if __name__ == "__main__":
    main()
