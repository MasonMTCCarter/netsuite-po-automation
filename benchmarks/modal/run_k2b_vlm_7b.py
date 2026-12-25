"""Modal K2b: Contender D (Qwen2.5-VL-7B-Instruct zero-shot on 500 test + 3x100 variance)."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "netsuite-po-bench-k2b-vlm-7b"
MODEL_7B = "Qwen/Qwen2.5-VL-7B-Instruct"
NUM_SHARDS = 4
CHECKPOINT_EVERY = 25
GPU_FALLBACK = ["L40S", "A100-40GB", "A10G", "L4"]

DATASET_ROOT = Path("/vol/dataset")
OUT_DIR = Path("/vol/outputs/k2b_vlm_7b")

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("netsuite-po-bench-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("netsuite-po-hf-cache", create_if_missing=True)

vlm_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch",
    "torchvision",
    "transformers>=4.49.0",
    "accelerate",
    "bitsandbytes",
    "qwen-vl-utils",
    "pypdfium2",
    "pypdf",
    "openpyxl",
    "beautifulsoup4",
    "lxml",
    "pillow",
)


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
        bnb_4bit_compute_dtype=torch.bfloat16,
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
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    return model, processor


def _build_vlm_inputs(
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

    messages, images = _build_vlm_inputs(quote_path, archetype, prompt, common)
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


def _run_shard_pass(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    shard_out: Path,
    temperature: float,
    tag: str,
    shard_id: int,
    common: Any,
) -> None:
    import torch

    done_ids = common.load_checkpoint_ids(shard_out)
    pending = [r for r in records if r["quote_id"] not in done_ids]
    if not pending:
        print(f"[Shard {shard_id} {tag}] Already complete.", flush=True)
        return

    buf: list[dict[str, Any]] = []
    for idx, rec in enumerate(pending, start=1):
        t0 = time.perf_counter()
        qid = rec["quote_id"]
        qpath = DATASET_ROOT / "data" / "test" / rec["file_path"]
        prompt = common.build_extraction_prompt(po_number=rec.get("po_number", ""))
        try:
            raw_text = _infer_single_quote(
                model, processor, qpath, rec["archetype"], prompt, temperature, common
            )
            payload: Any = common.parse_model_json(raw_text)
        except Exception as exc:
            gc.collect()
            torch.cuda.empty_cache()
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
            data_vol.commit()
            torch.cuda.empty_cache()
            print(f"[Shard {shard_id} {tag}] {idx}/{len(pending)}", flush=True)

    common.append_jsonl(shard_out, buf)
    data_vol.commit()
    print(f"[Shard {shard_id} {tag}] Completed {len(pending)} quotes.", flush=True)


@app.function(
    image=vlm_image,
    gpu=GPU_FALLBACK,
    timeout=7200,
    volumes={"/vol": data_vol, "/root/.cache/huggingface": hf_vol},
)
def run_vlm_shard(shard_id: int, num_shards: int) -> dict[str, str]:
    """Run one shard of Contender D (test + 3x variance) keeping the 7B model hot."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    data_vol.reload()
    sys.path.insert(0, str(DATASET_ROOT))
    import common
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Shard {shard_id}] Starting on {gpu_name}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_records = common.load_jsonl(DATASET_ROOT / "data" / "test" / "manifest.jsonl")
    variance_ids = common.load_variance_ids(DATASET_ROOT)
    variance_records = [r for r in test_records if r["quote_id"] in variance_ids]

    test_shard = test_records[shard_id::num_shards]
    var_shard = variance_records[shard_id::num_shards]

    model, processor = _load_vlm(MODEL_7B)
    hf_vol.commit()

    _run_shard_pass(
        model,
        processor,
        test_shard,
        OUT_DIR / f"_contender_d_test_shard{shard_id}.jsonl",
        0.0,
        "contender_d_qwen25_vl_7b",
        shard_id,
        common,
    )
    for pass_idx in (1, 2, 3):
        _run_shard_pass(
            model,
            processor,
            var_shard,
            OUT_DIR / f"_contender_d_var_p{pass_idx}_shard{shard_id}.jsonl",
            0.1,
            f"contender_d_var_p{pass_idx}",
            shard_id,
            common,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"shard_id": str(shard_id), "gpu": gpu_name}


@app.function(
    image=vlm_image,
    timeout=10800,
    volumes={"/vol": data_vol},
)
def orchestrate_k2b() -> dict[str, Any]:
    """Fan out K2b across parallel GPU shards, merge JSONLs, and run evaluate.py server-side."""
    data_vol.reload()
    sys.path.insert(0, str(DATASET_ROOT))
    import common

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shard_results = list(run_vlm_shard.map(range(NUM_SHARDS), [NUM_SHARDS] * NUM_SHARDS))
    print(f"[Orchestrator K2b] Shard workers finished: {shard_results}", flush=True)

    data_vol.reload()
    pred_d = OUT_DIR / "contender_d_vlm7b_predictions.jsonl"
    test_shards = [OUT_DIR / f"_contender_d_test_shard{i}.jsonl" for i in range(NUM_SHARDS)]
    merged_count = common.merge_shard_files(test_shards, pred_d)

    for pass_idx in (1, 2, 3):
        var_shards = [
            OUT_DIR / f"_contender_d_var_p{pass_idx}_shard{i}.jsonl" for i in range(NUM_SHARDS)
        ]
        common.merge_shard_files(var_shards, OUT_DIR / f"contender_d_vlm7b_variance_pass_{pass_idx}.jsonl")

    manifest_path = DATASET_ROOT / "data" / "test" / "manifest.jsonl"
    eval_summary = common.run_evaluate_script(
        DATASET_ROOT, manifest_path, pred_d, OUT_DIR / "contender_d_eval.json"
    )
    summary = {
        "contender_d": eval_summary,
        "merged_test_quotes": merged_count,
        "shards": shard_results,
    }
    (OUT_DIR / "kernel2b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_vol.commit()
    print("Modal K2b (Contender D) completed successfully.", flush=True)
    return summary


@app.local_entrypoint()
def main() -> None:
    call = orchestrate_k2b.spawn()
    print(f"Spawned Modal K2b orchestrator: {call.object_id}", flush=True)
