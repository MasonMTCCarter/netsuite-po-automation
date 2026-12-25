"""Azure AI Foundry multi-model benchmark runner (gpt-4.1-mini, gpt-oss-120b, Llama-3.3-70B)."""

from __future__ import annotations

import argparse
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


def _load_markdown_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {
        str(rec["quote_id"]): str(rec.get("markdown", ""))
        for rec in common.load_jsonl(path)
        if "quote_id" in rec
    }


def _call_foundry_chat(
    session: requests.Session,
    endpoint: str,
    api_key: str,
    deployment: str,
    prompt_text: str,
) -> tuple[str, dict[str, Any]]:
    base = endpoint.rstrip("/")
    url = f"{base}/openai/deployments/{deployment}/chat/completions"
    params = {"api-version": OPENAI_API_VERSION}
    headers = {"api-key": api_key, "Content-Type": "application/json"}

    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt_text}],
    }
    if deployment in HARMONY_REASONING_DEPLOYMENTS:
        # Omit response_format for gpt-oss Harmony models to avoid grammar/channel token collisions.
        payload["max_completion_tokens"] = 6144
        payload["reasoning_effort"] = "low"
    else:
        payload["response_format"] = {"type": "json_object"}
        payload["temperature"] = 0.0
        payload["max_tokens"] = 4096 if "llama" in deployment else 6144

    for attempt in range(6):
        resp = session.post(url, params=params, headers=headers, json=payload, timeout=120)
        if resp.status_code == 200:
            body = resp.json()
            content = str(body["choices"][0]["message"]["content"] or "")
            return content, body.get("usage", {})
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 5:
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(2**attempt, 20)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"Foundry {deployment} error ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError(f"Exhausted retries for deployment {deployment}.")


def _run_one_quote(
    rec: dict[str, Any],
    data_dir: Path,
    md_cache: dict[str, str],
    endpoint: str,
    api_key: str,
    deployment: str,
) -> dict[str, Any]:
    qid = rec["quote_id"]
    doc_text = md_cache.get(qid)
    if not doc_text:
        qpath = data_dir / rec["file_path"]
        doc_text = common.extract_plain_text(qpath, rec["archetype"])

    prompt = common.build_extraction_prompt(po_number=str(rec.get("po_number", "")))
    full_prompt = f"{prompt}\n\n{doc_text[:24_000]}"

    t0 = time.perf_counter()
    session = requests.Session()
    usage: dict[str, Any] = {}
    try:
        raw_text, usage = _call_foundry_chat(session, endpoint, api_key, deployment, full_prompt)
        parsed: Any = common.parse_model_json(raw_text)
    except Exception as exc:
        parsed = f"ERROR: {exc}"

    return {
        "quote_id": qid,
        "contender": f"azure_{deployment}",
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
        help="Run all 500 test quotes or the 100-quote variance/adversarial subset.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "data" / "test" / "manifest.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "runs" / "azure",
    )
    parser.add_argument("--endpoint", default=os.environ.get("AZURE_AI_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("--rg", default=os.environ.get("AZURE_RG", DEFAULT_RG))
    parser.add_argument("--account", default=os.environ.get("AZURE_AI_ACCOUNT", DEFAULT_ACCOUNT))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Limit to first N quotes (0 = all).")
    return parser.parse_args(argv)


def _run_deployment(
    deployment: str,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    md_cache: dict[str, str],
    api_key: str,
) -> None:
    slug = deployment.replace(".", "_").replace("-", "_")
    suffix = "_variance" if args.subset == "variance" else ""
    pred_out = args.out_dir / f"contender_azure_{slug}{suffix}_predictions.jsonl"
    done_ids = common.load_checkpoint_ids(pred_out)
    pending = [r for r in records if r["quote_id"] not in done_ids]
    print(f"[{deployment}] Total={len(records)} AlreadyDone={len(done_ids)} Pending={len(pending)}")

    data_dir = args.manifest.parent
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    _run_one_quote, rec, data_dir, md_cache, args.endpoint, api_key, deployment
                )
                for rec in pending
            ]
            completed = 0
            for fut in as_completed(futures):
                common.append_jsonl(pred_out, [fut.result()])
                completed += 1
                if completed % 25 == 0 or completed == len(pending):
                    print(f"[{deployment}] {completed}/{len(pending)} finished", flush=True)

    if args.limit == 0 and args.subset == "all":
        eval_out = args.out_dir / f"contender_azure_{slug}_eval.json"
        common.run_evaluate_script(REPO_ROOT / "benchmarks", args.manifest, pred_out, eval_out)
        print(f"[{deployment}] Wrote evaluation summary to {eval_out}")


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
