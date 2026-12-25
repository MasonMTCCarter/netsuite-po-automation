"""Kaggle Kernel 2 (GPU T4 x2): Contender C (Qwen2.5-VL-3B) + Contender D (Qwen2.5-VL-7B + 3x variance)."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CHECKPOINT_EVERY = 25
WORK_DIR = Path(os.environ.get("KAGGLE_WORK_DIR", "/kaggle/working"))
MODEL_3B = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_7B = "Qwen/Qwen2.5-VL-7B-Instruct"


def _install_dependencies() -> None:
    pkgs = [
        "qwen-vl-utils",
        "bitsandbytes",
        "accelerate",
        "transformers>=4.49.0",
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


def _load_vlm(model_id: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig

    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VlmCls
    except ImportError:
        from transformers import AutoModelForImageTextToText as VlmCls

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=256 * 28 * 28,
        max_pixels=768 * 28 * 28,
    )
    model = VlmCls.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()
    return model, processor


def _build_vlm_inputs(
    processor: Any,
    quote_path: Path,
    archetype: str,
    prompt: str,
    common: Any,
) -> tuple[list[dict[str, Any]], list[Any]]:
    if quote_path.suffix.lower() == ".pdf":
        images = common.render_pdf_images(quote_path, dpi=150, max_pages=6, max_side=1280)
        content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": content}], images

    doc_text = common.extract_plain_text(quote_path, archetype)[:18_000]
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": f"{prompt}\n\n{doc_text}"}],
        }
    ]
    return messages, []


def _infer_single_quote(
    model: Any,
    processor: Any,
    quote_path: Path,
    archetype: str,
    prompt: str,
    temperature: float,
    common: Any,
) -> str:
    import torch

    messages, images = _build_vlm_inputs(processor, quote_path, archetype, prompt, common)
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if images:
        inputs = processor(text=[chat_text], images=images, padding=True, return_tensors="pt")
    else:
        inputs = processor(text=[chat_text], padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)

    gen_kwargs: dict[str, Any] = {"max_new_tokens": 2048}
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    trimmed = output_ids[0][inputs["input_ids"].shape[1] :]
    return str(processor.decode(trimmed, skip_special_tokens=True))


def _vlm_worker(
    gpu_id: int,
    dataset_root_str: str,
    model_id: str,
    shard_records: list[dict[str, Any]],
    shard_out_str: str,
    temperature: float,
    tag: str,
) -> None:
    dataset_root = Path(dataset_root_str)
    sys.path.insert(0, str(dataset_root))
    import common
    import torch

    shard_out = Path(shard_out_str)
    done_ids = common.load_checkpoint_ids(shard_out)
    pending = [r for r in shard_records if r["quote_id"] not in done_ids]
    if not pending:
        return

    model, processor = _load_vlm(model_id)
    buf: list[dict[str, Any]] = []
    for idx, rec in enumerate(pending, start=1):
        t0 = time.perf_counter()
        qid = rec["quote_id"]
        qpath = dataset_root / "data" / "test" / rec["file_path"]
        prompt = common.build_extraction_prompt(po_number=rec.get("po_number", ""))
        try:
            raw_text = _infer_single_quote(
                model, processor, qpath, rec["archetype"], prompt, temperature, common
            )
            payload: Any = common.parse_model_json(raw_text)
        except Exception as exc:
            payload = f"ERROR: {exc}"
        buf.append({
            "quote_id": qid,
            "contender": tag,
            "latency_s": round(time.perf_counter() - t0, 4),
            "raw_output": payload,
        })
        if len(buf) >= CHECKPOINT_EVERY:
            common.append_jsonl(shard_out, buf)
            buf.clear()
            torch.cuda.empty_cache()
            print(f"[GPU {gpu_id} {tag}] {idx}/{len(pending)}", flush=True)

    common.append_jsonl(shard_out, buf)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _run_sharded_vlm(
    dataset_root: Path,
    model_id: str,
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
        (str(dataset_root), model_id, shards[i], str(shard_paths[i]), temperature, tag)
        for i in range(n_gpus)
    ]
    common.run_data_parallel(_vlm_worker, args_list)
    common.merge_shard_files(shard_paths, out_path)
    return out_path


def main() -> None:
    _install_dependencies()
    dataset_root = _locate_dataset_root()
    sys.path.insert(0, str(dataset_root))
    import common

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_root / "data" / "test" / "manifest.jsonl"
    test_records = common.load_jsonl(manifest_path)
    variance_ids = common.load_variance_ids(dataset_root)
    variance_records = [r for r in test_records if r["quote_id"] in variance_ids]

    pred_c = _run_sharded_vlm(
        dataset_root,
        MODEL_3B,
        test_records,
        WORK_DIR / "contender_c_vlm3b_predictions.jsonl",
        temperature=0.0,
        tag="contender_c_qwen25_vl_3b",
        common=common,
    )
    pred_d = _run_sharded_vlm(
        dataset_root,
        MODEL_7B,
        test_records,
        WORK_DIR / "contender_d_vlm7b_predictions.jsonl",
        temperature=0.0,
        tag="contender_d_qwen25_vl_7b",
        common=common,
    )
    for pass_idx in (1, 2, 3):
        _run_sharded_vlm(
            dataset_root,
            MODEL_7B,
            variance_records,
            WORK_DIR / f"contender_d_vlm7b_variance_pass_{pass_idx}.jsonl",
            temperature=0.1,
            tag=f"contender_d_var_p{pass_idx}",
            common=common,
        )

    summary = {
        "contender_c": common.run_evaluate_script(
            dataset_root, manifest_path, pred_c, WORK_DIR / "contender_c_eval.json"
        ),
        "contender_d": common.run_evaluate_script(
            dataset_root, manifest_path, pred_d, WORK_DIR / "contender_d_eval.json"
        ),
    }
    (WORK_DIR / "kernel2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Kernel 2 completed successfully.", flush=True)


if __name__ == "__main__":
    main()
