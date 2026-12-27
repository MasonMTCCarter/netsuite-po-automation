"""Azure AI Foundry multi-model benchmark runner (text + multimodal vision)."""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "kaggle"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "azure"))
import common  # noqa: E402
from doc_intelligence import (  # noqa: E402
    DEFAULT_ACCOUNT,
    DEFAULT_ENDPOINT,
    DEFAULT_RG,
    resolve_azure_key,
)

OPENAI_API_VERSION = "2024-12-01-preview"
HARMONY_REASONING_DEPLOYMENTS = {"gpt-oss-120b"}


def _is_reasoning_deployment(deployment: str) -> bool:
    low = deployment.lower()
    return (
        deployment in HARMONY_REASONING_DEPLOYMENTS
        or low.startswith("o1")
        or low.startswith("o3")
        or low.startswith("o4")
        or low.startswith("gpt-5")
    )


def _load_markdown_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {
        str(rec["quote_id"]): str(rec.get("markdown", ""))
        for rec in common.load_jsonl(path)
        if "quote_id" in rec
    }


def _encode_pdf_image_parts(
    quote_path: Path, quote_id: str, page_cache_dir: Path | None
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    if page_cache_dir is not None:
        cached = sorted((page_cache_dir / quote_id).glob("page_*.jpg"))
        if cached:
            for img_path in cached[:10]:
                b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                })
            return parts

    images = common.render_pdf_images(quote_path, dpi=180, max_pages=10, max_side=1600)
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
        })
    return parts


def _build_message_content(
    rec: dict[str, Any],
    data_dir: Path,
    md_cache: dict[str, str],
    vision: bool,
    page_cache_dir: Path | None,
) -> str | list[dict[str, Any]]:
    prompt = common.build_extraction_prompt(po_number=str(rec.get("po_number", "")))
    qpath = data_dir / rec["file_path"]
    if vision and qpath.suffix.lower() == ".pdf":
        parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        parts.extend(_encode_pdf_image_parts(qpath, str(rec["quote_id"]), page_cache_dir))
        return parts

    doc_text = md_cache.get(str(rec["quote_id"])) if not vision else None
    if not doc_text:
        doc_text = common.extract_plain_text(qpath, rec["archetype"])
    return f"{prompt}\n\n{doc_text[:24_000]}"


def _build_chat_payload(
    deployment: str,
    content: str | list[dict[str, Any]],
    temperature: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"messages": [{"role": "user", "content": content}]}
    if deployment in HARMONY_REASONING_DEPLOYMENTS:
        payload["max_completion_tokens"] = 6144
        payload["reasoning_effort"] = "low"
    elif _is_reasoning_deployment(deployment):
        payload["max_completion_tokens"] = 8192
        payload["response_format"] = {"type": "json_object"}
        if not deployment.lower().startswith(("o1", "o3", "o4")):
            payload["reasoning_effort"] = "low"
    else:
        payload["response_format"] = {"type": "json_object"}
        payload["temperature"] = temperature
        low = deployment.lower()
        if "phi-4" in low:
            payload["max_tokens"] = 2048
        elif "llama" in low:
            payload["max_tokens"] = 4096
        else:
            payload["max_tokens"] = 6144
    return payload


def _call_foundry_chat(
    session: requests.Session,
    endpoint: str,
    api_key: str,
    deployment: str,
    content: str | list[dict[str, Any]],
    temperature: float,
) -> tuple[str, dict[str, Any]]:
    base = endpoint.rstrip("/")
    url = f"{base}/openai/deployments/{deployment}/chat/completions"
    params = {"api-version": OPENAI_API_VERSION}
    headers = {"api-key": api_key, "Content-Type": "application/json"}
    payload = _build_chat_payload(deployment, content, temperature)

    for attempt in range(6):
        resp = session.post(url, params=params, headers=headers, json=payload, timeout=180)
        if resp.status_code == 200:
            body = resp.json()
            text = str(body["choices"][0]["message"]["content"] or "")
            return text, body.get("usage", {})
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 5:
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(2**attempt, 20)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"Foundry {deployment} error ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError(f"Exhausted retries for deployment {deployment}.")


def _build_responses_content(
    rec: dict[str, Any],
    data_dir: Path,
) -> list[dict[str, Any]]:
    prompt = common.build_extraction_prompt(po_number=str(rec.get("po_number", "")))
    qpath = data_dir / rec["file_path"]
    if qpath.suffix.lower() == ".pdf":
        pdf_b64 = base64.b64encode(qpath.read_bytes()).decode("ascii")
        return [
            {
                "type": "input_file",
                "filename": qpath.name,
                "file_data": f"data:application/pdf;base64,{pdf_b64}",
            },
            {"type": "input_text", "text": prompt},
        ]
    doc_text = common.extract_plain_text(qpath, rec["archetype"])
    return [{"type": "input_text", "text": f"{prompt}\n\n{doc_text[:24_000]}"}]


def _extract_responses_text(body: dict[str, Any]) -> str:
    if body.get("output_text"):
        return str(body["output_text"])
    chunks: list[str] = []
    for item in body.get("output", []):
        for part in item.get("content", []):
            if part.get("type") == "output_text" and part.get("text"):
                chunks.append(str(part["text"]))
    return "\n".join(chunks)


def _call_foundry_responses(
    session: requests.Session,
    endpoint: str,
    api_key: str,
    deployment: str,
    content: list[dict[str, Any]],
    temperature: float,
) -> tuple[str, dict[str, Any]]:
    base = endpoint.rstrip("/")
    url = f"{base}/openai/v1/responses"
    headers = {"api-key": api_key, "Content-Type": "application/json"}
    payload: dict[str, Any] = {
        "model": deployment,
        "input": [{"role": "user", "content": content}],
        "text": {"format": {"type": "json_object"}},
        "max_output_tokens": 6144,
        "temperature": temperature,
    }

    for attempt in range(6):
        resp = session.post(url, headers=headers, json=payload, timeout=180)
        if resp.status_code == 200:
            body = resp.json()
            return _extract_responses_text(body), body.get("usage", {})
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 5:
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(2**attempt, 20)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"Foundry Responses {deployment} error ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError(f"Exhausted retries for Responses deployment {deployment}.")


def _run_one_quote(
    rec: dict[str, Any],
    data_dir: Path,
    md_cache: dict[str, str],
    endpoint: str,
    api_key: str,
    deployment: str,
    *,
    vision: bool,
    native_pdf: bool,
    page_cache_dir: Path | None,
    temperature: float,
    contender_tag: str,
) -> dict[str, Any]:
    qid = rec["quote_id"]
    t0 = time.perf_counter()
    session = requests.Session()
    usage: dict[str, Any] = {}
    try:
        if native_pdf:
            resp_content = _build_responses_content(rec, data_dir)
            raw_text, usage = _call_foundry_responses(
                session, endpoint, api_key, deployment, resp_content, temperature
            )
        else:
            content = _build_message_content(rec, data_dir, md_cache, vision, page_cache_dir)
            raw_text, usage = _call_foundry_chat(
                session, endpoint, api_key, deployment, content, temperature
            )
        parsed: Any = common.parse_model_json(raw_text)
    except Exception as exc:
        parsed = f"ERROR: {exc}"

    return {
        "quote_id": qid,
        "contender": contender_tag,
        "latency_s": round(time.perf_counter() - t0, 4),
        "usage": usage,
        "raw_output": parsed,
    }


def _select_records(
    manifest_path: Path,
    subset: str,
    limit: int,
) -> list[dict[str, Any]]:
    records = common.load_jsonl(manifest_path)
    if subset == "variance":
        var_ids = common.load_variance_ids(REPO_ROOT / "benchmarks")
        records = [r for r in records if r["quote_id"] in var_ids]
    if limit > 0:
        records = records[:limit]
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Azure Foundry LLM contenders on test quotes.")
    parser.add_argument(
        "--deployments",
        nargs="+",
        default=["gpt-4.1-mini", "gpt-oss-120b"],
        help="Azure deployment names to benchmark.",
    )
    parser.add_argument(
        "--subset",
        choices=("all", "variance"),
        default="all",
        help="Run all quotes in manifest or the 100-quote variance/adversarial subset.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "data" / "test" / "manifest.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "runs" / "synthetic" / "azure",
    )
    parser.add_argument("--endpoint", default=os.environ.get("AZURE_AI_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("--rg", default=os.environ.get("AZURE_RG", DEFAULT_RG))
    parser.add_argument("--account", default=os.environ.get("AZURE_AI_ACCOUNT", DEFAULT_ACCOUNT))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Limit to first N quotes (0 = all).")
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Send rendered PDF page images directly instead of OCR Markdown text.",
    )
    parser.add_argument(
        "--native-pdf",
        action="store_true",
        help="Send raw PDF bytes via Azure OpenAI Responses API (input_file).",
    )
    parser.add_argument(
        "--page-cache-dir",
        type=Path,
        default=None,
        help="Optional directory containing pre-rendered <quote_id>/page_*.jpg images.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--tag-suffix", default="", help="Optional suffix for output files/tags.")
    parser.add_argument(
        "--eval-subset",
        action="store_true",
        help="Run evaluate.py even when --subset variance is used.",
    )
    return parser.parse_args(argv)


def _output_stem(deployment: str, args: argparse.Namespace) -> str:
    slug = deployment.replace(".", "_").replace("-", "_")
    parts = [f"contender_azure_{slug}"]
    if args.native_pdf:
        parts.append("native_pdf")
    elif args.vision:
        parts.append("vision")
    if args.subset == "variance":
        parts.append("variance")
    if args.tag_suffix:
        parts.append(args.tag_suffix.strip("_"))
    return "_".join(parts)


def _run_deployment(
    deployment: str,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    md_cache: dict[str, str],
    api_key: str,
) -> None:
    stem = _output_stem(deployment, args)
    contender_tag = stem.removeprefix("contender_")
    pred_out = args.out_dir / f"{stem}_predictions.jsonl"
    done_ids = common.load_checkpoint_ids(pred_out)
    pending = [r for r in records if r["quote_id"] not in done_ids]
    print(f"[{stem}] Total={len(records)} AlreadyDone={len(done_ids)} Pending={len(pending)}")

    data_dir = args.manifest.parent
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    _run_one_quote,
                    rec,
                    data_dir,
                    md_cache,
                    args.endpoint,
                    api_key,
                    deployment,
                    vision=args.vision,
                    native_pdf=args.native_pdf,
                    page_cache_dir=args.page_cache_dir,
                    temperature=args.temperature,
                    contender_tag=contender_tag,
                )
                for rec in pending
            ]
            completed = 0
            for fut in as_completed(futures):
                common.append_jsonl(pred_out, [fut.result()])
                completed += 1
                if completed % 25 == 0 or completed == len(pending):
                    print(f"[{stem}] {completed}/{len(pending)} finished", flush=True)

    if args.limit == 0 and (args.subset == "all" or args.eval_subset):
        eval_manifest = args.manifest
        if args.subset == "variance":
            eval_manifest = args.out_dir / f"_{stem}_manifest.jsonl"
            eval_manifest.write_text(
                "\n".join(common.json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
        eval_out = args.out_dir / f"{stem}_eval.json"
        common.run_evaluate_script(REPO_ROOT / "benchmarks", eval_manifest, pred_out, eval_out)
        print(f"[{stem}] Wrote evaluation summary to {eval_out}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    api_key = resolve_azure_key(args.rg, args.account)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_cache = _load_markdown_cache(args.out_dir / "doc_intel_markdown.jsonl")
    records = _select_records(args.manifest, args.subset, args.limit)
    print(f"[Foundry] Loaded {len(md_cache)} cached DocIntel Markdown entries.")

    for deployment in args.deployments:
        _run_deployment(deployment, records, args, md_cache, api_key)


if __name__ == "__main__":
    main()
