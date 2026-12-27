"""OpenRouter benchmark runner (resumable, native PDF + vision + text, spend-guarded)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "kaggle"))
import common  # noqa: E402

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
APP_REFERER = "https://github.com/MasonMTCCarter/netsuite-po-automation"
APP_TITLE = "NetSuite-PO-Generator-Public"
DEFAULT_PAGE_CACHE = (
    REPO_ROOT
    / "benchmarks"
    / "runs"
    / "real_world"
    / "kaggle"
    / "g1_real_world_v2"
    / "kbench_frontier"
    / "page_cache"
)
DEFAULT_MD_CACHE = (
    REPO_ROOT / "benchmarks" / "runs" / "real_world" / "azure" / "doc_intel_markdown.jsonl"
)


class InsufficientCreditsError(RuntimeError):
    """Raised when OpenRouter returns HTTP 401/402 (auth or credit failure)."""


class SpendLimitExceededError(RuntimeError):
    """Raised when cumulative run spend reaches --max-spend."""


class SpendTracker:
    """Thread-safe cumulative USD spend tracker with a hard ceiling."""

    def __init__(self, max_spend: float) -> None:
        self.max_spend = max_spend
        self.total_usd = 0.0
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.max_spend > 0 and self.total_usd >= self.max_spend:
                raise SpendLimitExceededError(
                    f"Reached --max-spend guardrail (${self.total_usd:.4f} >= ${self.max_spend:.2f})."
                )

    def add(self, cost: Any) -> float:
        try:
            delta = float(cost) if cost is not None else 0.0
        except (TypeError, ValueError):
            delta = 0.0
        with self._lock:
            self.total_usd += max(delta, 0.0)
            return self.total_usd


class RateLimiter:
    """Thread-safe minimum-interval gate for rate-limited tiers (e.g. :free 20 RPM)."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = max(min_interval, 0.0)
        self._last_start = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.perf_counter()
            if self._last_start > 0:
                gap = now - self._last_start
                if gap < self.min_interval:
                    time.sleep(self.min_interval - gap)
            self._last_start = time.perf_counter()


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


def _load_markdown_cache(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    return {
        str(rec["quote_id"]): str(rec.get("markdown", ""))
        for rec in common.load_jsonl(path)
        if "quote_id" in rec
    }


def _input_mode(args: argparse.Namespace) -> str:
    if args.text_only:
        return "text"
    if args.vision:
        return "vision"
    return "native_pdf"


def _page_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.stem)
    return (int(match.group(1)), path.name) if match else (sys.maxsize, path.name)


def _encode_pdf_pages(quote_id: str, qpath: Path, page_cache: Path | None) -> list[str]:
    if page_cache is not None:
        qdir = page_cache / quote_id
        cached = sorted(qdir.glob("page_*.jpg"), key=_page_sort_key) if qdir.exists() else []
        if cached:
            return [base64.b64encode(p.read_bytes()).decode("utf-8") for p in cached[:10]]
    images = common.render_pdf_images(qpath)
    encoded: list[str] = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        encoded.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
    return encoded


def _build_vision_parts(
    quote_id: str, qpath: Path, prompt: str, page_cache: Path | None
) -> list[dict[str, Any]]:
    pages_b64 = _encode_pdf_pages(quote_id, qpath, page_cache)
    parts: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        for b64 in pages_b64
    ]
    parts.append({"type": "text", "text": prompt})
    return parts


def _build_message_and_plugins(
    rec: dict[str, Any],
    data_dir: Path,
    *,
    mode: str,
    page_cache: Path | None,
    md_cache: dict[str, str],
) -> tuple[Any, list[dict[str, Any]] | None]:
    prompt = common.build_extraction_prompt(
        po_number=str(rec.get("po_number", "")),
        company_name=str(rec.get("vendor_name", "")),
    )
    qid = str(rec["quote_id"])
    qpath = data_dir / rec["file_path"]
    if qpath.suffix.lower() == ".pdf" and mode == "native_pdf":
        pdf_b64 = base64.b64encode(qpath.read_bytes()).decode("utf-8")
        content = [
            {
                "type": "file",
                "file": {
                    "filename": qpath.name,
                    "file_data": f"data:application/pdf;base64,{pdf_b64}",
                },
            },
            {"type": "text", "text": prompt},
        ]
        plugins = [{"id": "file-parser", "pdf": {"engine": "native"}}]
        return content, plugins
    if qpath.suffix.lower() == ".pdf" and mode == "vision":
        return _build_vision_parts(qid, qpath, prompt, page_cache), None
    cached_md = md_cache.get(qid, "") if mode == "text" else ""
    plain_text = cached_md if cached_md.strip() else common.extract_plain_text(qpath, str(rec.get("archetype", "")))
    return f"{prompt}\n\n--- SOURCE DOCUMENT ---\n{plain_text[:48_000]}", None


def _extract_choice_text(body: dict[str, Any]) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    msg = choices[0].get("message", {})
    content = msg.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(t for t in parts if t).strip()
    return ""


def _build_payload(
    model: str,
    content: Any,
    plugins: list[dict[str, Any]] | None,
    *,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if plugins:
        payload["plugins"] = plugins
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    if model.startswith("openai/"):
        payload["response_format"] = {"type": "json_object"}
    return payload


def _call_openrouter(
    api_key: str,
    model: str,
    content: Any,
    plugins: list[dict[str, Any]] | None,
    *,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str = "",
) -> tuple[str, dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": APP_REFERER,
        "X-Title": APP_TITLE,
    }
    payload = _build_payload(
        model,
        content,
        plugins,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )
    for attempt in range(6):
        resp = requests.post(OPENROUTER_CHAT_URL, headers=headers, json=payload, timeout=180)
        if resp.status_code == 200:
            body = resp.json()
            return _extract_choice_text(body), body.get("usage", {})
        if resp.status_code in (401, 402):
            raise InsufficientCreditsError(
                f"OpenRouter {resp.status_code} auth/credit error: {resp.text[:300]}"
            )
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 5:
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(10 * (attempt + 1), 60)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"OpenRouter {model} error ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError(f"Exhausted retries for OpenRouter model {model}.")


def _model_slug(model: str) -> str:
    return model.replace("/", "_").replace(".", "_").replace("-", "_").replace(":", "_").lower()


def _select_records(manifest_path: Path, subset: str, limit: int) -> list[dict[str, Any]]:
    records = common.load_jsonl(manifest_path)
    if subset == "variance":
        var_ids = common.load_variance_ids(REPO_ROOT / "benchmarks")
        records = [r for r in records if r["quote_id"] in var_ids]
    if limit > 0:
        records = records[:limit]
    return records


def _make_stem(model: str, args: argparse.Namespace) -> str:
    parts = [f"contender_openrouter_{_model_slug(model)}", _input_mode(args)]
    if args.subset == "variance":
        parts.append("variance")
    if args.tag_suffix:
        parts.append(args.tag_suffix.strip("_"))
    return "_".join(parts)


def _run_one_quote(
    rec: dict[str, Any],
    data_dir: Path,
    api_key: str,
    model: str,
    *,
    args: argparse.Namespace,
    contender_tag: str,
    spend: SpendTracker,
    limiter: RateLimiter,
    md_cache: dict[str, str],
) -> dict[str, Any]:
    spend.check()
    limiter.wait()
    content, plugins = _build_message_and_plugins(
        rec,
        data_dir,
        mode=_input_mode(args),
        page_cache=args.page_cache,
        md_cache=md_cache,
    )
    t0 = time.perf_counter()
    usage: dict[str, Any] = {}
    try:
        raw_text, usage = _call_openrouter(
            api_key,
            model,
            content,
            plugins,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
        )
        spend.add(usage.get("cost"))
        parsed: Any = common.parse_model_json(raw_text)
    except (InsufficientCreditsError, SpendLimitExceededError):
        raise
    except Exception as exc:
        parsed = f"ERROR: {exc}"
    return {
        "quote_id": rec["quote_id"],
        "contender": contender_tag,
        "latency_s": round(time.perf_counter() - t0, 4),
        "usage": usage,
        "raw_output": parsed,
    }


def _evaluate_if_ready(
    stem: str,
    records: list[dict[str, Any]],
    pred_out: Path,
    args: argparse.Namespace,
) -> None:
    if args.limit != 0 or not (args.subset == "all" or args.eval_subset):
        return
    eval_manifest = args.manifest
    if args.subset == "variance":
        eval_manifest = args.out_dir / f"_{stem}_manifest.jsonl"
        eval_manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    eval_out = args.out_dir / f"{stem}_eval.json"
    common.run_evaluate_script(REPO_ROOT / "benchmarks", eval_manifest, pred_out, eval_out)
    print(f"[{stem}] Wrote evaluation summary to {eval_out}", flush=True)


def _run_pending(
    pending: list[dict[str, Any]],
    *,
    stem: str,
    contender_tag: str,
    pred_out: Path,
    model: str,
    args: argparse.Namespace,
    api_key: str,
    spend: SpendTracker,
    limiter: RateLimiter,
    md_cache: dict[str, str],
) -> bool:
    data_dir = args.manifest.parent
    write_lock = threading.Lock()
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                _run_one_quote,
                rec,
                data_dir,
                api_key,
                model,
                args=args,
                contender_tag=contender_tag,
                spend=spend,
                limiter=limiter,
                md_cache=md_cache,
            ): rec
            for rec in pending
        }
        for fut in as_completed(futures):
            try:
                result = fut.result()
            except (InsufficientCreditsError, SpendLimitExceededError) as exc:
                print(f"[{stem}] Stopping cleanly: {exc}", flush=True)
                for pending_fut in futures:
                    pending_fut.cancel()
                return False
            with write_lock:
                common.append_jsonl(pred_out, [result])
                completed += 1
            raw = result["raw_output"]
            status = "ERR" if isinstance(raw, str) and raw.startswith("ERROR:") else "OK"
            cost = result["usage"].get("cost")
            cost_s = f", ${float(cost):.4f}" if isinstance(cost, (int, float)) else ""
            print(
                f"[{stem}] {completed}/{len(pending)} {result['quote_id']} "
                f"({status}, {result['latency_s']:.2f}s{cost_s}, cum=${spend.total_usd:.4f})",
                flush=True,
            )
    return True


def _run_model(
    model: str,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    api_key: str,
    spend: SpendTracker,
    limiter: RateLimiter,
    md_cache: dict[str, str],
) -> bool:
    stem = _make_stem(model, args)
    contender_tag = stem.removeprefix("contender_")
    pred_out = args.out_dir / f"{stem}_predictions.jsonl"
    done_ids = common.load_checkpoint_ids(pred_out)
    pending = [r for r in records if r["quote_id"] not in done_ids]
    print(
        f"[{stem}] Total={len(records)} AlreadyDone={len(done_ids)} Pending={len(pending)} "
        f"(mode={_input_mode(args)}, workers={args.workers}, temp={args.temperature}, "
        f"interval={args.min_interval}s, max_spend=${args.max_spend:.2f})",
        flush=True,
    )
    finished = True
    if pending:
        finished = _run_pending(
            pending,
            stem=stem,
            contender_tag=contender_tag,
            pred_out=pred_out,
            model=model,
            args=args,
            api_key=api_key,
            spend=spend,
            limiter=limiter,
            md_cache=md_cache,
        )
    if finished:
        _evaluate_if_ready(stem, records, pred_out, args)
    return finished


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OpenRouter models on quotes (native PDF, vision, or text).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["openai/gpt-6-luna", "anthropic/claude-sonnet-5"],
        help="OpenRouter model IDs.",
    )
    parser.add_argument("--subset", choices=("all", "variance"), default="all")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "data" / "real_world" / "manifest.jsonl",
    )
    parser.add_argument("--page-cache", type=Path, default=DEFAULT_PAGE_CACHE)
    parser.add_argument("--md-cache", type=Path, default=DEFAULT_MD_CACHE)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "runs" / "real_world" / "openrouter",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", default="", help="Optional OpenRouter reasoning effort (e.g. low, medium, high).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-interval", type=float, default=0.0)
    parser.add_argument("--max-spend", type=float, default=3.50)
    parser.add_argument("--vision", action="store_true", help="Send cached/rendered PDF page JPEGs.")
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--tag-suffix", default="")
    parser.add_argument("--eval-subset", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    _load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY in .env")

    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_cache = _load_markdown_cache(args.md_cache) if args.text_only else {}
    records = _select_records(args.manifest, args.subset, args.limit)
    spend = SpendTracker(args.max_spend)
    limiter = RateLimiter(args.min_interval)
    for model in args.models:
        if not _run_model(model, records, args, api_key, spend, limiter, md_cache):
            break
    print(f"[openrouter] Total tracked run spend: ${spend.total_usd:.4f}", flush=True)


if __name__ == "__main__":
    main()
