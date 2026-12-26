"""Kaggle Kernel 3 (GPU T4 x2): QLoRA fine-tuning of Qwen2.5-7B-Instruct on 500 train quotes + 500 test eval."""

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

CHECKPOINT_EVERY = 25
WORK_DIR = Path(os.environ.get("KAGGLE_WORK_DIR", "/kaggle/working"))
ADAPTER_DIR = WORK_DIR / "lora_adapter"
TEXT_CACHE_DIR = Path("/tmp/qlora_text_cache")
BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def _install_dependencies() -> None:
    pkgs = [
        "peft>=0.13.0",
        "trl>=0.12.0",
        "bitsandbytes",
        "accelerate",
        "transformers>=4.46.0",
        "datasets",
        "pypdf",
        "pypdfium2",
        "rapidocr-onnxruntime",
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


def _locate_pretrained_adapter() -> Path | None:
    env_dir = os.environ.get("LORA_ADAPTER_DIR")
    if env_dir and (Path(env_dir) / "adapter_model.safetensors").exists():
        return Path(env_dir)
    for cand in (
        ADAPTER_DIR,
        Path("/kaggle/input/netsuite-po-contender-e-lora-adapter"),
        Path("/kaggle/input/datasets/bluethirty4u/netsuite-po-contender-e-lora-adapter"),
    ):
        if (cand / "adapter_model.safetensors").exists():
            return cand
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for match in kaggle_input.rglob("adapter_model.safetensors"):
            return match.parent
    return None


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
    dataset_root: Path,
    split: str,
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
        qpath = dataset_root / "data" / split / rec["file_path"]
        doc_text = _extract_quote_text(qpath, rec["archetype"], ocr_engine, common)
        cache_file.write_text(doc_text, encoding="utf-8")
        if idx % 100 == 0:
            print(f"[Cache {split}] Extracted {idx}/{len(records)}", flush=True)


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
        fp16=True,
        bf16=False,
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


def _train_qlora_subprocess(dataset_root_str: str, train_records: list[dict[str, Any]]) -> None:
    """Fine-tune a 4-bit QLoRA adapter in a child process so GPU 0 VRAM is fully reclaimed."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, dataset_root_str)
    import common
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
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

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[QLoRA] Saved lightweight LoRA adapter to {ADAPTER_DIR}", flush=True)


def train_qlora_adapter(dataset_root: Path, train_records: list[dict[str, Any]]) -> None:
    """Run QLoRA training in an isolated spawned subprocess to prevent residual GPU 0 VRAM."""
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_train_qlora_subprocess, args=(str(dataset_root), train_records))
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"QLoRA training subprocess failed with exit code {proc.exitcode}")


def _infer_lora_record(
    model: Any,
    tokenizer: Any,
    rec: dict[str, Any],
    common: Any,
) -> dict[str, Any]:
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
        "contender": "contender_e_qwen7b_qlora",
        "latency_s": round(time.perf_counter() - t0, 4),
        "raw_output": payload,
    }


def _eval_lora_worker(
    gpu_id: int,
    dataset_root_str: str,
    adapter_dir_str: str,
    shard_records: list[dict[str, Any]],
    shard_out_str: str,
) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    dataset_root = Path(dataset_root_str)
    sys.path.insert(0, str(dataset_root))
    import common
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    shard_out = Path(shard_out_str)
    done_ids = common.load_checkpoint_ids(shard_out)
    pending = [r for r in shard_records if r["quote_id"] not in done_ids]
    if not pending:
        return

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir_str)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir_str)
    model.eval()

    buf: list[dict[str, Any]] = []
    for idx, rec in enumerate(pending, start=1):
        buf.append(_infer_lora_record(model, tokenizer, rec, common))
        if len(buf) >= CHECKPOINT_EVERY:
            common.append_jsonl(shard_out, buf)
            buf.clear()
            torch.cuda.empty_cache()
            print(f"[GPU {gpu_id} QLoRA Eval] {idx}/{len(pending)}", flush=True)

    common.append_jsonl(shard_out, buf)
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _install_dependencies()
    dataset_root = _locate_dataset_root()
    sys.path.insert(0, str(dataset_root))
    import common
    import torch

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    test_manifest = dataset_root / "data" / "test" / "manifest.jsonl"
    test_records = common.load_jsonl(test_manifest)

    adapter_dir = _locate_pretrained_adapter()
    if adapter_dir is None:
        train_manifest = dataset_root / "data" / "train" / "manifest.jsonl"
        train_records = common.load_jsonl(train_manifest)
        _build_text_cache(dataset_root, "train", train_records, common)
        train_qlora_adapter(dataset_root, train_records)
        adapter_dir = ADAPTER_DIR
    else:
        print(f"[QLoRA] Using pre-trained adapter at {adapter_dir}; skipping training.", flush=True)

    _build_text_cache(dataset_root, "test", test_records, common)

    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    shards = [test_records[i::n_gpus] for i in range(n_gpus)]
    shard_paths = [WORK_DIR / f"_qlora_eval_gpu{i}.jsonl" for i in range(n_gpus)]
    args_list = [
        (str(dataset_root), str(adapter_dir), shards[i], str(shard_paths[i]))
        for i in range(n_gpus)
    ]
    common.run_data_parallel(_eval_lora_worker, args_list)

    pred_path = WORK_DIR / "contender_e_qlora_predictions.jsonl"
    common.merge_shard_files(shard_paths, pred_path)
    common.run_evaluate_script(
        dataset_root,
        test_manifest,
        pred_path,
        WORK_DIR / "contender_e_qlora_eval.json",
    )
    print("Kernel 3 completed successfully.", flush=True)


if __name__ == "__main__":
    main()
