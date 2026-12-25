"""Modal K3: QLoRA fine-tuning of Qwen2.5-7B-Instruct on 500 train quotes + parallel 500 test eval."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "netsuite-po-bench-k3-qlora"
BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
NUM_EVAL_SHARDS = 4
CHECKPOINT_EVERY = 25
TRAIN_GPU_FALLBACK = ["L40S", "A100-40GB", "A10G", "L4"]
EVAL_GPU_FALLBACK = ["L40S", "A10G", "L4", "A100-40GB"]

DATASET_ROOT = Path("/vol/dataset")
TEXT_CACHE_DIR = Path("/vol/cache/qlora_text_cache")
OUT_DIR = Path("/vol/outputs/k3_qlora")
ADAPTER_DIR = OUT_DIR / "lora_adapter"

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("netsuite-po-bench-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("netsuite-po-hf-cache", create_if_missing=True)

qlora_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch",
    "transformers>=4.46.0",
    "accelerate",
    "bitsandbytes",
    "peft>=0.13.0",
    "trl>=0.12.0",
    "datasets",
    "pypdf",
    "pypdfium2",
    "rapidocr-onnxruntime",
    "openpyxl",
    "beautifulsoup4",
    "lxml",
    "pillow",
).apt_install("libgl1", "libglib2.0-0", "libxcb1")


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


def _build_split_cache(split: str, records: list[dict[str, Any]], ocr_engine: Any, common: Any) -> None:
    TEXT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for idx, rec in enumerate(records, start=1):
        qid = rec["quote_id"]
        cache_file = TEXT_CACHE_DIR / f"{qid}.txt"
        if cache_file.exists():
            continue
        qpath = DATASET_ROOT / "data" / split / rec["file_path"]
        doc_text = _extract_quote_text(qpath, rec["archetype"], ocr_engine, common)
        cache_file.write_text(doc_text, encoding="utf-8")
        if idx % 100 == 0:
            data_vol.commit()
            print(f"[Cache {split}] Extracted {idx}/{len(records)}", flush=True)
    data_vol.commit()


def _format_training_example(rec: dict[str, Any], tokenizer: Any, common: Any) -> dict[str, str]:
    qid = rec["quote_id"]
    doc_text = (TEXT_CACHE_DIR / f"{qid}.txt").read_text(encoding="utf-8", errors="replace")[:14_000]
    prompt = common.build_extraction_prompt(po_number=rec.get("po_number", ""))
    target_json = json.dumps(rec["ground_truth"], ensure_ascii=False)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Extract the NetSuite purchase order JSON:\n\n{doc_text}"},
        {"role": "assistant", "content": target_json},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


def _build_sft_trainer(model: Any, tokenizer: Any, dataset: Any, peft_config: Any) -> Any:
    from trl import SFTConfig, SFTTrainer

    sft_config = SFTConfig(
        output_dir="/tmp/qlora_train_tmp",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=False,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        dataset_text_field="text",
        max_length=3072,
    )
    try:
        return SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=dataset,
            peft_config=peft_config,
            args=sft_config,
        )
    except TypeError:
        return SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            peft_config=peft_config,
            args=sft_config,
        )


@app.function(
    image=qlora_image,
    cpu=4.0,
    timeout=3600,
    volumes={"/vol": data_vol},
)
def prepare_text_caches() -> dict[str, int]:
    """Build RapidOCR + plain-text caches for train and test splits on the Modal Volume."""
    data_vol.reload()
    sys.path.insert(0, str(DATASET_ROOT))
    import common
    from rapidocr_onnxruntime import RapidOCR

    train_records = common.load_jsonl(DATASET_ROOT / "data" / "train" / "manifest.jsonl")
    test_records = common.load_jsonl(DATASET_ROOT / "data" / "test" / "manifest.jsonl")
    ocr_engine = RapidOCR()
    _build_split_cache("train", train_records, ocr_engine, common)
    _build_split_cache("test", test_records, ocr_engine, common)
    return {"train": len(train_records), "test": len(test_records)}


@app.function(
    image=qlora_image,
    gpu=TRAIN_GPU_FALLBACK,
    timeout=7200,
    volumes={"/vol": data_vol, "/root/.cache/huggingface": hf_vol},
)
def train_qlora_adapter() -> str:
    """Fine-tune a 4-bit QLoRA adapter on the 500-quote train split and persist to Volume."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    data_vol.reload()
    sys.path.insert(0, str(DATASET_ROOT))
    import common
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[QLoRA Train] Starting on {gpu_name}", flush=True)

    train_records = common.load_jsonl(DATASET_ROOT / "data" / "train" / "manifest.jsonl")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    hf_vol.commit()

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    formatted = [_format_training_example(r, tokenizer, common) for r in train_records]
    train_ds = Dataset.from_list(formatted)
    trainer = _build_sft_trainer(model, tokenizer, train_ds, peft_config)
    trainer.train()

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    data_vol.commit()

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[QLoRA Train] Saved adapter to {ADAPTER_DIR} on {gpu_name}", flush=True)
    return gpu_name


def _infer_lora_record(model: Any, tokenizer: Any, rec: dict[str, Any], common: Any) -> dict[str, Any]:
    import torch

    t0 = time.perf_counter()
    qid = rec["quote_id"]
    doc_text = (TEXT_CACHE_DIR / f"{qid}.txt").read_text(encoding="utf-8", errors="replace")[:18_000]
    prompt = common.build_extraction_prompt(po_number=rec.get("po_number", ""))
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
                max_new_tokens=2048,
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
        "contender": "contender_e_qwen7b_qlora",
        "latency_s": round(time.perf_counter() - t0, 4),
        "raw_output": payload,
    }


@app.function(
    image=qlora_image,
    gpu=EVAL_GPU_FALLBACK,
    timeout=3600,
    volumes={"/vol": data_vol, "/root/.cache/huggingface": hf_vol},
)
def eval_lora_shard(shard_id: int, num_shards: int) -> dict[str, str]:
    """Evaluate the saved QLoRA adapter on one shard of the 500 test quotes."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    data_vol.reload()
    sys.path.insert(0, str(DATASET_ROOT))
    import common
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[QLoRA Eval Shard {shard_id}] Starting on {gpu_name}", flush=True)

    test_records = common.load_jsonl(DATASET_ROOT / "data" / "test" / "manifest.jsonl")
    shard_records = test_records[shard_id::num_shards]
    shard_out = OUT_DIR / f"_qlora_eval_shard{shard_id}.jsonl"
    done_ids = common.load_checkpoint_ids(shard_out)
    pending = [r for r in shard_records if r["quote_id"] not in done_ids]
    if not pending:
        return {"shard_id": str(shard_id), "gpu": gpu_name}

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.eval()

    buf: list[dict[str, Any]] = []
    for idx, rec in enumerate(pending, start=1):
        buf.append(_infer_lora_record(model, tokenizer, rec, common))
        if len(buf) >= CHECKPOINT_EVERY:
            common.append_jsonl(shard_out, buf)
            buf.clear()
            data_vol.commit()
            torch.cuda.empty_cache()
            print(f"[QLoRA Eval Shard {shard_id}] {idx}/{len(pending)}", flush=True)

    common.append_jsonl(shard_out, buf)
    data_vol.commit()
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return {"shard_id": str(shard_id), "gpu": gpu_name}


@app.function(
    image=qlora_image,
    timeout=10800,
    volumes={"/vol": data_vol},
)
def orchestrate_k3() -> dict[str, Any]:
    """Run OCR cache -> QLoRA training -> 4-way parallel test eval -> evaluate.py server-side."""
    data_vol.reload()
    sys.path.insert(0, str(DATASET_ROOT))
    import common

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_counts = prepare_text_caches.remote()
    print(f"[Orchestrator K3] Text cache ready: {cache_counts}", flush=True)

    train_gpu = train_qlora_adapter.remote()
    print(f"[Orchestrator K3] Training finished on {train_gpu}", flush=True)

    eval_shards = list(eval_lora_shard.map(range(NUM_EVAL_SHARDS), [NUM_EVAL_SHARDS] * NUM_EVAL_SHARDS))
    print(f"[Orchestrator K3] Eval shards finished: {eval_shards}", flush=True)

    data_vol.reload()
    pred_path = OUT_DIR / "predictions.jsonl"
    shard_paths = [OUT_DIR / f"_qlora_eval_shard{i}.jsonl" for i in range(NUM_EVAL_SHARDS)]
    merged_count = common.merge_shard_files(shard_paths, pred_path)

    test_manifest = DATASET_ROOT / "data" / "test" / "manifest.jsonl"
    metrics = common.run_evaluate_script(
        DATASET_ROOT, test_manifest, pred_path, OUT_DIR / "summary_metrics.json"
    )
    summary = {
        "train_gpu": train_gpu,
        "eval_shards": eval_shards,
        "merged_test_quotes": merged_count,
        "metrics": metrics,
    }
    (OUT_DIR / "kernel3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_vol.commit()
    print("Modal K3 (QLoRA) completed successfully.", flush=True)
    return summary


@app.local_entrypoint()
def main() -> None:
    call = orchestrate_k3.spawn()
    print(f"Spawned Modal K3 orchestrator: {call.object_id}", flush=True)
