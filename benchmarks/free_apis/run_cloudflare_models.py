"""Cloudflare Workers AI benchmark runner (resumable, apples-to-apples with Azure/Kaggle)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "kaggle"))
import common  # noqa: E402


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


def _extract_cf_text(body: dict[str, Any]) -> str:
    result = body.get("result")
    if isinstance(result, dict):
        if "response" in result:
            resp = result["response"]
            return json.dumps(resp) if isinstance(resp, (dict, list)) else str(resp or "")
        choices = result.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message", {})
            return str(msg.get("content") or "")
    return json.dumps(result)


class CloudflareDailyQuotaError(RuntimeError):
    """Raised when Cloudflare Workers AI returns a daily 10,000-Neuron 429 error."""


def _is_daily_quota_error(status_code: int, body_text: str) -> bool:
    if status_code != 429:
        return False
    lowered = body_text.lower()
    return "daily free allocation" in lowered or '"code":4006' in lowered or "used up your daily" in lowered


def _call_cloudflare(
    session: requests.Session,
    account_id: str,
    api_token: str,
    model: str,
    prompt_text: str,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    for attempt in range(6):
        resp = session.post(url, headers=headers, json=payload, timeout=180)
        if resp.status_code == 200:
            body = resp.json()
            text = _extract_cf_text(body)
            usage = body.get("result", {}).get("usage", {}) if isinstance(body.get("result"), dict) else {}
            return text, usage if isinstance(usage, dict) else {}
        if _is_daily_quota_error(resp.status_code, resp.text):
            raise CloudflareDailyQuotaError(
                f"Cloudflare {model} daily Neuron quota exhausted (429): {resp.text[:300]}"
            )
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 5:
            wait_s = min(2**attempt, 20)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"Cloudflare {model} error ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError(f"Exhausted retries for Cloudflare model {model}.")


def _run_one_quote(
    rec: dict[str, Any],
    data_dir: Path,
    md_cache: dict[str, str],
    account_id: str,
    api_token: str,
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
        raw_text, usage = _call_cloudflare(
            session,
            account_id,
            api_token,
            model,
            full_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        parsed: Any = common.parse_model_json(raw_text)
    except CloudflareDailyQuotaError:
        raise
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
    parser = argparse.ArgumentParser(description="Run Cloudflare Workers AI models on quotes.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["@cf/meta/llama-4-scout-17b-16e-instruct"],
        help="Cloudflare Workers AI model IDs.",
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
        default=REPO_ROOT / "benchmarks" / "runs" / "real_world" / "cloudflare",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--tag-suffix", default="")
    parser.add_argument("--eval-subset", action="store_true")
    return parser.parse_args(argv)


def _execute_pending_quotes(
    pending: list[dict[str, Any]],
    pred_out: Path,
    stem: str,
    model: str,
    args: argparse.Namespace,
    md_cache: dict[str, str],
    account_id: str,
    api_token: str,
    contender_tag: str,
) -> bool:
    """Run pending quotes in a thread pool; return True if daily quota was hit."""
    data_dir = args.manifest.parent
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                _run_one_quote,
                rec,
                data_dir,
                md_cache,
                account_id,
                api_token,
                model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                contender_tag=contender_tag,
            )
            for rec in pending
        ]
        completed = 0
        for fut in as_completed(futures):
            try:
                common.append_jsonl(pred_out, [fut.result()])
            except CloudflareDailyQuotaError as exc:
                print(f"[{stem}] {exc} — cancelling remaining quotes.", flush=True)
                for other in futures:
                    other.cancel()
                return True
            completed += 1
            if completed % 10 == 0 or completed == len(pending):
                print(f"[{stem}] {completed}/{len(pending)} finished", flush=True)
    return False


def _run_model(
    model: str,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    md_cache: dict[str, str],
    account_id: str,
    api_token: str,
) -> None:
    parts = [f"contender_cf_{_model_slug(model)}"]
    if args.subset == "variance":
        parts.append("variance")
    if args.tag_suffix:
        parts.append(args.tag_suffix.strip("_"))
    stem = "_".join(parts)
    contender_tag = stem.removeprefix("contender_")
    pred_out = args.out_dir / f"{stem}_predictions.jsonl"
    done_ids = common.load_checkpoint_ids(pred_out)
    pending = [r for r in records if r["quote_id"] not in done_ids]
    print(f"[{stem}] Total={len(records)} AlreadyDone={len(done_ids)} Pending={len(pending)}")

    if pending and _execute_pending_quotes(
        pending, pred_out, stem, model, args, md_cache, account_id, api_token, contender_tag
    ):
        return

    if args.limit == 0 and (args.subset == "all" or args.eval_subset):
        eval_manifest = args.manifest
        if args.subset == "variance":
            eval_manifest = args.out_dir / f"_{stem}_manifest.jsonl"
            eval_manifest.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
        eval_out = args.out_dir / f"{stem}_eval.json"
        common.run_evaluate_script(REPO_ROOT / "benchmarks", eval_manifest, pred_out, eval_out)
        print(f"[{stem}] Wrote evaluation summary to {eval_out}")


def main(argv: list[str] | None = None) -> None:
    _load_dotenv(REPO_ROOT / ".env")
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN in .env")

    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_cache = _load_markdown_cache(args.md_cache)
    records = _select_records(args.manifest, args.subset, args.limit)
    print(f"[Cloudflare] Loaded {len(md_cache)} cached DocIntel Markdown entries.")

    for model in args.models:
        _run_model(model, records, args, md_cache, account_id, api_token)


if __name__ == "__main__":
    main()
