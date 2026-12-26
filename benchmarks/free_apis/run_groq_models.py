"""Groq Free Tier benchmark runner (resumable, apples-to-apples with Azure/Cloudflare)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "kaggle"))
import common  # noqa: E402

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) NetSuitePOBench/1.0"
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _load_markdown_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {
        str(rec["quote_id"]): str(rec.get("markdown", ""))
        for rec in common.load_jsonl(path)
        if "quote_id" in rec
    }


def _retry_delay(resp: requests.Response, attempt: int) -> float:
    retry_after = resp.headers.get("retry-after") or resp.headers.get("x-ratelimit-reset-tokens")
    if retry_after:
        match = re.search(r"(\d+(?:\.\d+)?)", retry_after)
        if match:
            return min(float(match.group(1)) + 1.0, 65.0)
    return min(float(2 ** (attempt + 1)), 45.0)


def _call_groq(
    session: requests.Session,
    api_key: str,
    model: str,
    prompt_text: str,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    for attempt in range(8):
        resp = session.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=180)
        if resp.status_code == 200:
            body = resp.json()
            msg = body.get("choices", [{}])[0].get("message", {})
            text = str(msg.get("content") or "")
            usage = body.get("usage") or {}
            return text, usage if isinstance(usage, dict) else {}
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 7:
            time.sleep(_retry_delay(resp, attempt))
            continue
        raise RuntimeError(f"Groq {model} error ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError(f"Exhausted retries for Groq model {model}.")


def _strip_think_and_parse(raw_text: str) -> Any:
    cleaned = THINK_RE.sub("", raw_text).strip()
    return common.parse_model_json(cleaned or raw_text)


def _run_one_quote(
    rec: dict[str, Any],
    data_dir: Path,
    md_cache: dict[str, str],
    api_key: str,
    model: str,
    *,
    temperature: float,
    max_tokens: int,
    contender_tag: str,
) -> dict[str, Any]:
    qid = rec["quote_id"]
    prompt = common.build_extraction_prompt(po_number=str(rec.get("po_number", "")))
    qpath = data_dir / rec["file_path"]
    doc_text = md_cache.get(str(qid)) or common.extract_plain_text(qpath, rec["archetype"])
    full_prompt = f"{prompt}\n\n{doc_text[:24_000]}"

    t0 = time.perf_counter()
    session = requests.Session()
    usage: dict[str, Any] = {}
    try:
        raw_text, usage = _call_groq(
            session,
            api_key,
            model,
            full_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        parsed: Any = _strip_think_and_parse(raw_text)
    except Exception as exc:
        parsed = f"ERROR: {exc}"

    return {
        "quote_id": qid,
        "contender": contender_tag,
        "latency_s": round(time.perf_counter() - t0, 4),
        "usage": usage,
        "raw_output": parsed,
    }


def _model_slug(model: str) -> str:
    leaf = model.split("/")[-1]
    return leaf.replace(".", "_").replace("-", "_").lower()


def _select_records(manifest_path: Path, subset: str, limit: int) -> list[dict[str, Any]]:
    records = common.load_jsonl(manifest_path)
    if subset == "variance":
        var_ids = common.load_variance_ids(REPO_ROOT / "benchmarks")
        records = [r for r in records if r["quote_id"] in var_ids]
    if limit > 0:
        records = records[:limit]
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Groq Free Tier models on quotes.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen/qwen3.8-27b", "openai/gpt-oss-120b"],
        help="Groq model IDs.",
    )
    parser.add_argument("--subset", choices=("all", "variance"), default="all")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "data" / "real_world" / "manifest.jsonl",
    )
    parser.add_argument(
        "--md-cache",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "runs" / "real_world" / "azure" / "doc_intel_markdown.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "runs" / "real_world" / "groq",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--tag-suffix", default="")
    parser.add_argument("--eval-subset", action="store_true")
    return parser.parse_args(argv)


def _run_model(
    model: str,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    md_cache: dict[str, str],
    api_key: str,
) -> None:
    parts = [f"contender_groq_{_model_slug(model)}"]
    if args.subset == "variance":
        parts.append("variance")
    if args.tag_suffix:
        parts.append(args.tag_suffix.strip("_"))
    stem = "_".join(parts)
    contender_tag = stem.removeprefix("contender_")
    pred_out = args.out_dir / f"{stem}_predictions.jsonl"
    done_ids = common.load_checkpoint_ids(pred_out)
    pending = [r for r in records if r["quote_id"] not in done_ids]
    print(f"[{stem}] Total={len(records)} AlreadyDone={len(done_ids)} Pending={len(pending)}", flush=True)

    data_dir = args.manifest.parent
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    _run_one_quote,
                    rec,
                    data_dir,
                    md_cache,
                    api_key,
                    model,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    contender_tag=contender_tag,
                )
                for rec in pending
            ]
            completed = 0
            for fut in as_completed(futures):
                common.append_jsonl(pred_out, [fut.result()])
                completed += 1
                if completed % 10 == 0 or completed == len(pending):
                    print(f"[{stem}] {completed}/{len(pending)} finished", flush=True)

    if args.limit == 0 and (args.subset == "all" or args.eval_subset):
        eval_manifest = args.manifest
        if args.subset == "variance":
            eval_manifest = args.out_dir / f"_{stem}_manifest.jsonl"
            eval_manifest.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
        eval_out = args.out_dir / f"{stem}_eval.json"
        common.run_evaluate_script(REPO_ROOT / "benchmarks", eval_manifest, pred_out, eval_out)
        print(f"[{stem}] Wrote evaluation summary to {eval_out}", flush=True)


def main(argv: list[str] | None = None) -> None:
    _load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY in .env")

    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_cache = _load_markdown_cache(args.md_cache)
    records = _select_records(args.manifest, args.subset, args.limit)
    print(f"[Groq] Loaded {len(md_cache)} cached DocIntel Markdown entries.", flush=True)

    for model in args.models:
        _run_model(model, records, args, md_cache, api_key)


if __name__ == "__main__":
    main()
