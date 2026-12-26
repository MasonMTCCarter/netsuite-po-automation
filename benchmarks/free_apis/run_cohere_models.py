"""Cohere Trial API benchmark runner (resumable, v2 Chat API, vision + text modes)."""

from __future__ import annotations

import argparse
import base64
import email.utils
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "kaggle"))
import common  # noqa: E402

COHERE_CHAT_URL = "https://api.cohere.com/v2/chat"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) NetSuitePOBench/1.0"
SYSTEM_PROMPT = (
    "You are a data extraction assistant for NetSuite imports. "
    "Follow all extraction rules strictly and output ONLY a valid JSON object "
    "matching the requested schema."
)
DEFAULT_MODELS = [
    "command-a-plus-05-2026",
    "command-a-vision-07-2025",
    "command-a-03-2025",
]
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
VISION_MODELS = frozenset(
    {
        "command-a-plus-05-2026",
        "command-a-vision-07-2025",
        "c4ai-aya-vision-32b",
    }
)
REASONING_MODELS = frozenset(
    {
        "command-a-plus-05-2026",
        "command-a-reasoning-08-2025",
    }
)
MODEL_MAX_OUTPUT_TOKENS: dict[str, int] = {
    "command-a-plus-05-2026": 64000,
    "command-a-reasoning-08-2025": 32000,
    "command-a-vision-07-2025": 8000,
    "command-a-03-2025": 8000,
}
TEXT_CHAR_LIMIT = 48_000


class CohereMonthlyQuotaError(RuntimeError):
    """Raised when Cohere returns a monthly Trial API quota exhaustion error."""


@dataclass
class _RunState:
    api_calls: int = 0
    last_call_start: float = 0.0
    disabled_params: dict[str, set[str]] = field(default_factory=dict)

    def disabled_for(self, model: str) -> set[str]:
        return self.disabled_params.setdefault(model, set())


@dataclass
class _CallResult:
    text: str
    usage: dict[str, Any]
    finish_reason: str
    thinking_chars: int


@dataclass(frozen=True)
class _PayloadConfig:
    model: str
    temperature: float
    max_tokens: int
    thinking_budget: int
    delay_s: float = 0.0


@dataclass(frozen=True)
class _ContentContext:
    data_dir: Path
    md_cache: dict[str, str]
    page_cache: Path
    mode: str


@dataclass(frozen=True)
class _RunnerConfig:
    args: argparse.Namespace
    md_cache: dict[str, str]
    api_key: str
    state: _RunState


@dataclass(frozen=True)
class _ModelRunContext:
    model: str
    mode: str
    stem: str
    contender_tag: str
    pred_out: Path
    runner: _RunnerConfig


def _is_env_assignment_line(line: str) -> bool:
    return bool(line) and not line.startswith("#") and "=" in line


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not _is_env_assignment_line(line):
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


def _model_slug(model: str) -> str:
    leaf = model.split("/")[-1]
    return leaf.replace(".", "_").replace("-", "_").lower()


def _resolve_mode(model: str, requested_mode: str) -> str:
    if requested_mode != "auto":
        return requested_mode
    return "vision" if model in VISION_MODELS else "text"


def _resolve_max_tokens(
    model: str,
    requested: int,
    thinking_budget: int,
    *,
    use_thinking: bool,
) -> int:
    cap = MODEL_MAX_OUTPUT_TOKENS.get(model, 8000)
    has_budget = use_thinking and thinking_budget > 0
    needed = requested + thinking_budget if has_budget else requested
    return min(needed, cap)


_EXPLICIT_MONTHLY_MARKERS = (
    "monthly quota",
    "monthly limit",
    "monthly trial",
    "calls this month",
    "quota exceeded",
    "quota exhausted",
    "exceeded your quota",
    "exceeded your monthly",
    "insufficient quota",
    "trial limit reached",
)
_MONTHLY_RE = re.compile(r"/\s*month\b|per[\s-]month\b|\bmonthly\b|\b1000\s+(?:api\s+)?calls\b")
_MINUTE_RE = re.compile(r"/\s*min(?:ute)?\b|per[\s-]min(?:ute)?\b")
_UNSUPPORTED_PARAM_MARKERS = (
    "not supported",
    "unsupported",
    "unknown field",
    "unknown parameter",
    "unrecognized",
    "not allowed",
    "not available",
    "cannot be used",
    "invalid field",
    "invalid parameter",
)
_PARAM_CONSTRAINT_MARKERS = (
    "must be",
    "is required",
    "exceeds",
    "out of range",
    "cannot exceed",
    "should be",
)
_PARAM_DISABLE_CHECKS = (
    ("response_format", ("response_format", "json_object")),
    ("temperature", ("temperature",)),
    ("thinking", ("thinking",)),
)
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


def _is_monthly_quota_error(status_code: int, body_text: str) -> bool:
    if status_code not in (402, 403, 429):
        return False
    compact = re.sub(r"\s+", " ", body_text.lower()).replace(",", "")
    if any(marker in compact for marker in _EXPLICIT_MONTHLY_MARKERS):
        return True
    if status_code == 403 or _MINUTE_RE.search(compact):
        return False
    return bool(_MONTHLY_RE.search(compact))


def _clamp_delay(seconds: float) -> float:
    return min(max(seconds, 1.0), 65.0)


def _parse_http_date_delay(raw_value: str) -> float | None:
    try:
        dt = email.utils.parsedate_to_datetime(raw_value)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return _clamp_delay(dt.timestamp() - time.time() + 1.0)


def _parse_retry_header(raw_value: str) -> float | None:
    stripped = raw_value.strip()
    if not stripped:
        return None
    try:
        val = float(stripped)
    except ValueError:
        return _parse_http_date_delay(stripped)
    delta = (val - time.time()) if val > 1_000_000_000 else val
    return _clamp_delay(delta + 1.0)


def _retry_delay(resp: requests.Response, attempt: int) -> float:
    for header in ("retry-after", "x-ratelimit-reset"):
        raw = resp.headers.get(header)
        if not raw:
            continue
        parsed = _parse_retry_header(str(raw))
        if parsed is not None:
            return parsed
    return min(float(2 ** (attempt + 1)), 45.0)


def _pace_request(state: _RunState, min_delay: float) -> None:
    if state.last_call_start > 0 and min_delay > 0:
        elapsed = time.perf_counter() - state.last_call_start
        if elapsed < min_delay:
            time.sleep(min_delay - elapsed)
    state.last_call_start = time.perf_counter()


def _is_text_block(block: dict[str, Any]) -> bool:
    btype = block.get("type")
    return btype == "text" or (btype is None and "text" in block)


def _parse_content_block(block: Any) -> tuple[str | None, int]:
    if not isinstance(block, dict):
        return None, 0
    if block.get("type") == "thinking":
        return None, len(str(block.get("thinking") or ""))
    if not _is_text_block(block):
        return None, 0
    raw = block.get("text")
    text = str(raw).strip() if raw is not None else ""
    return (text if text else None), 0


def _extract_cohere_content(body: dict[str, Any]) -> tuple[str, int]:
    """Return (final_text_block, thinking_char_count) from a Cohere v2 Chat response."""
    content = (body.get("message") or {}).get("content")
    if isinstance(content, str):
        return content.strip(), 0
    if not isinstance(content, list):
        return "", 0

    text_blocks: list[str] = []
    thinking_chars = 0
    for block in content:
        text, thought_len = _parse_content_block(block)
        thinking_chars += thought_len
        if text:
            text_blocks.append(text)
    return (text_blocks[-1] if text_blocks else ""), thinking_chars


def _is_unsupported_param_message(lowered: str) -> bool:
    if any(marker in lowered for marker in _PARAM_CONSTRAINT_MARKERS):
        return False
    return any(marker in lowered for marker in _UNSUPPORTED_PARAM_MARKERS)


def _should_disable_param(
    param: str,
    keywords: tuple[str, ...],
    lowered: str,
    payload: dict[str, Any],
) -> bool:
    if param == "thinking" and "token_budget" in lowered:
        return False
    return param in payload and any(kw in lowered for kw in keywords)


def _maybe_disable_param(
    resp_text: str,
    payload: dict[str, Any],
    disabled: set[str],
) -> str | None:
    lowered = resp_text.lower()
    if not _is_unsupported_param_message(lowered):
        return None
    # Check temperature before thinking so "temperature is not supported with
    # thinking enabled" disables temperature rather than mandatory thinking.
    for param, keywords in _PARAM_DISABLE_CHECKS:
        if _should_disable_param(param, keywords, lowered, payload):
            payload.pop(param, None)
            disabled.add(param)
            return param
    return None


def _is_thinking_enabled(config: _PayloadConfig, disabled: set[str]) -> bool:
    return (
        config.model in REASONING_MODELS
        and config.thinking_budget > 0
        and "thinking" not in disabled
    )


def _build_payload(
    config: _PayloadConfig,
    user_content: str | list[dict[str, Any]],
    disabled: set[str],
) -> dict[str, Any]:
    use_thinking = _is_thinking_enabled(config, disabled)
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": _resolve_max_tokens(
            config.model, config.max_tokens, config.thinking_budget, use_thinking=use_thinking
        ),
    }
    if "temperature" not in disabled:
        payload["temperature"] = config.temperature
    # Reasoning models (e.g. command-a-plus-05-2026) loop to MAX_TOKENS when
    # thinking is combined with response_format={"type": "json_object"}.
    if config.model not in REASONING_MODELS and "response_format" not in disabled:
        payload["response_format"] = {"type": "json_object"}
    if use_thinking:
        payload["thinking"] = {"type": "enabled", "token_budget": config.thinking_budget}
    return payload


def _parse_success_response(resp: requests.Response) -> _CallResult:
    body = resp.json()
    text, thinking_chars = _extract_cohere_content(body)
    usage = body.get("usage")
    return _CallResult(
        text=text,
        usage=usage if isinstance(usage, dict) else {},
        finish_reason=str(body.get("finish_reason") or ""),
        thinking_chars=thinking_chars,
    )


def _handle_non_200(
    resp: requests.Response,
    model: str,
    payload: dict[str, Any],
    disabled: set[str],
) -> bool:
    """Handle non-200 error classification; return True if caller should retry immediately."""
    if _is_monthly_quota_error(resp.status_code, resp.text):
        raise CohereMonthlyQuotaError(
            f"Cohere {model} monthly quota exhausted ({resp.status_code}): {resp.text[:300]}"
        )
    if resp.status_code != 400:
        return False
    dropped = _maybe_disable_param(resp.text, payload, disabled)
    if not dropped:
        return False
    print(f"[Cohere:{model}] Rejected '{dropped}' (400); retrying without it.", flush=True)
    return True


def _call_cohere(
    session: requests.Session,
    config: _PayloadConfig,
    user_content: str | list[dict[str, Any]],
    runner: _RunnerConfig,
) -> _CallResult:
    headers = {
        "Authorization": f"Bearer {runner.api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    disabled = runner.state.disabled_for(config.model)
    payload = _build_payload(config, user_content, disabled)
    for attempt in range(8):
        _pace_request(runner.state, config.delay_s)
        runner.state.api_calls += 1
        resp = session.post(COHERE_CHAT_URL, headers=headers, json=payload, timeout=480)
        if resp.status_code == 200:
            return _parse_success_response(resp)
        if _handle_non_200(resp, config.model, payload, disabled):
            continue
        if resp.status_code in _RETRYABLE_STATUSES and attempt < 7:
            time.sleep(_retry_delay(resp, attempt))
            continue
        raise RuntimeError(f"Cohere {config.model} error ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError(f"Exhausted retries for Cohere model {config.model}.")


def _page_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.stem)
    return (int(match.group(1)), path.name) if match else (sys.maxsize, path.name)


def _encode_pil_image(img: Any, max_side: int | None = None) -> str:
    target = img
    if max_side is not None:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side))
        target = rgb
    buf = io.BytesIO()
    target.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _render_pdf_pdftoppm(
    qpath: Path,
    *,
    dpi: int,
    max_pages: int,
    max_side: int,
) -> list[str]:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmpdir:
        prefix = Path(tmpdir) / "page"
        cmd = [
            "pdftoppm", "-jpeg", "-r", str(dpi), "-f", "1", "-l", str(max_pages),
            str(qpath), str(prefix),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        encoded: list[str] = []
        for img_path in sorted(Path(tmpdir).glob("page-*.jpg"), key=_page_sort_key):
            with Image.open(img_path) as img:
                encoded.append(_encode_pil_image(img, max_side=max_side))
        return encoded


def _encode_pdf_pages(quote_id: str, qpath: Path, page_cache: Path) -> tuple[list[str], str]:
    qdir = page_cache / quote_id
    cached = sorted(qdir.glob("page_*.jpg"), key=_page_sort_key) if qdir.exists() else []
    if cached:
        return [base64.b64encode(p.read_bytes()).decode("utf-8") for p in cached], "cache"
    try:
        images = common.render_pdf_images(qpath, dpi=150, max_pages=6, max_side=1280)
    except ModuleNotFoundError:
        if not shutil.which("pdftoppm"):
            raise
        return _render_pdf_pdftoppm(qpath, dpi=150, max_pages=6, max_side=1280), "rendered"
    return [_encode_pil_image(img) for img in images], "rendered"


def _build_vision_pdf_content(
    qid: str, qpath: Path, prompt: str, page_cache: Path
) -> tuple[list[dict[str, Any]], str]:
    pages_b64, src = _encode_pdf_pages(qid, qpath, page_cache)
    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    blocks.extend(
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        for b64 in pages_b64
    )
    return blocks, f"pdf_{src}:{len(pages_b64)}p"


def _build_text_document(
    qid: str, qpath: Path, archetype: str, ctx: _ContentContext
) -> tuple[str, str]:
    if ctx.mode == "text":
        cached_md = ctx.md_cache.get(qid, "")
        if cached_md.strip():
            return cached_md, "md_cache"
        return common.extract_plain_text(qpath, archetype), "plain_text"
    doc_text = common.extract_plain_text(qpath, archetype)
    src = "raw_txt" if qpath.suffix.lower() == ".txt" else "plain_text"
    return doc_text, src


def _build_user_content(
    rec: dict[str, Any], ctx: _ContentContext
) -> tuple[str | list[dict[str, Any]], str]:
    qid = str(rec["quote_id"])
    prompt = common.build_extraction_prompt(
        po_number=str(rec.get("po_number", "")),
        company_name=str(rec.get("vendor_name", "")),
    )
    qpath = ctx.data_dir / rec["file_path"]
    if ctx.mode == "vision" and qpath.suffix.lower() == ".pdf":
        return _build_vision_pdf_content(qid, qpath, prompt, ctx.page_cache)
    doc_text, src = _build_text_document(qid, qpath, str(rec.get("archetype", "")), ctx)
    return f"{prompt}\n\n--- SOURCE DOCUMENT ---\n{doc_text[:TEXT_CHAR_LIMIT]}", src


def _run_one_quote(
    session: requests.Session,
    rec: dict[str, Any],
    ctx: _ModelRunContext,
) -> dict[str, Any]:
    args = ctx.runner.args
    content_ctx = _ContentContext(
        data_dir=args.manifest.parent,
        md_cache=ctx.runner.md_cache,
        page_cache=args.page_cache,
        mode=ctx.mode,
    )
    payload_cfg = _PayloadConfig(
        model=ctx.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        thinking_budget=args.thinking_budget,
        delay_s=args.delay,
    )
    user_content, input_src = _build_user_content(rec, content_ctx)
    t0 = time.perf_counter()
    usage: dict[str, Any] = {}
    finish_reason = ""
    thinking_chars = 0
    try:
        res = _call_cohere(session, payload_cfg, user_content, ctx.runner)
        usage, finish_reason, thinking_chars = res.usage, res.finish_reason, res.thinking_chars
        parsed: Any = common.parse_model_json(res.text)
    except CohereMonthlyQuotaError:
        raise
    except Exception as exc:
        parsed = f"ERROR: {exc}"

    return {
        "quote_id": rec["quote_id"],
        "contender": ctx.contender_tag,
        "model": ctx.model,
        "mode": ctx.mode,
        "input_source": input_src,
        "latency_s": round(time.perf_counter() - t0, 4),
        "finish_reason": finish_reason,
        "thinking_chars": thinking_chars,
        "usage": usage,
        "raw_output": parsed,
    }


def _select_records(manifest_path: Path, subset: str, limit: int) -> list[dict[str, Any]]:
    records = common.load_jsonl(manifest_path)
    if subset == "variance":
        var_ids = common.load_variance_ids(REPO_ROOT / "benchmarks")
        records = [r for r in records if r["quote_id"] in var_ids]
    if limit > 0:
        records = records[:limit]
    return records


def _build_stem(model: str, mode: str, subset: str, tag_suffix: str) -> str:
    parts = [f"contender_cohere_{_model_slug(model)}", mode]
    if subset == "variance":
        parts.append("variance")
    if tag_suffix:
        parts.append(tag_suffix.strip("_"))
    return "_".join(parts)


def _is_cached_pdf(rec: dict[str, Any], data_dir: Path, page_cache: Path) -> bool:
    if (data_dir / rec["file_path"]).suffix.lower() != ".pdf":
        return False
    return any((page_cache / str(rec["quote_id"])).glob("page_*.jpg"))


def _describe_dry_run(ctx: _ModelRunContext, pending: list[dict[str, Any]]) -> None:
    args = ctx.runner.args
    use_thinking = ctx.model in REASONING_MODELS and args.thinking_budget > 0
    eff_max = _resolve_max_tokens(
        ctx.model, args.max_tokens, args.thinking_budget, use_thinking=use_thinking
    )
    data_dir = args.manifest.parent
    cached_pdfs = sum(1 for r in pending if _is_cached_pdf(r, data_dir, args.page_cache))
    md_hits = sum(1 for r in pending if str(r["quote_id"]) in ctx.runner.md_cache)
    print(
        f"[DRY-RUN:{ctx.stem}] model={ctx.model} mode={ctx.mode} max_tokens={eff_max} "
        f"thinking={args.thinking_budget if use_thinking else 'off'} "
        f"pending={len(pending)} cached_pdfs={cached_pdfs} md_hits={md_hits}",
        flush=True,
    )


def _evaluate_run(ctx: _ModelRunContext, records: list[dict[str, Any]]) -> None:
    args = ctx.runner.args
    eval_manifest = args.manifest
    if args.subset == "variance":
        eval_manifest = args.out_dir / f"_{ctx.stem}_manifest.jsonl"
        eval_manifest.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n",
            encoding="utf-8",
        )
    eval_out = args.out_dir / f"{ctx.stem}_eval.json"
    common.run_evaluate_script(REPO_ROOT / "benchmarks", eval_manifest, ctx.pred_out, eval_out)
    print(f"[{ctx.stem}] Wrote evaluation summary to {eval_out}", flush=True)


def _format_result_status(raw_out: Any) -> str:
    if isinstance(raw_out, dict):
        return "JSON"
    if isinstance(raw_out, str) and raw_out.startswith("ERROR:"):
        return "ERR"
    return "RAW"


def _should_evaluate_run(args: argparse.Namespace) -> bool:
    if args.skip_eval or args.limit != 0:
        return False
    return args.subset == "all" or bool(args.eval_subset)


def _execute_pending_quotes(ctx: _ModelRunContext, pending: list[dict[str, Any]]) -> bool:
    session = requests.Session()
    for idx, rec in enumerate(pending, start=1):
        try:
            result = _run_one_quote(session, rec, ctx)
        except CohereMonthlyQuotaError as exc:
            print(f"[{ctx.stem}] {exc} — stopping cleanly.", flush=True)
            return True
        common.append_jsonl(ctx.pred_out, [result])
        status = _format_result_status(result["raw_output"])
        print(
            f"[{ctx.stem}] {idx}/{len(pending)} {rec['quote_id']} "
            f"({status}, {result['latency_s']:.2f}s, {result['finish_reason']})",
            flush=True,
        )
    return False


def _run_model(model: str, records: list[dict[str, Any]], runner: _RunnerConfig) -> bool:
    """Run pending quotes for one model; return True if monthly quota was hit."""
    args = runner.args
    mode = _resolve_mode(model, args.mode)
    stem = _build_stem(model, mode, args.subset, args.tag_suffix)
    ctx = _ModelRunContext(
        model=model,
        mode=mode,
        stem=stem,
        contender_tag=stem.removeprefix("contender_"),
        pred_out=args.out_dir / f"{stem}_predictions.jsonl",
        runner=runner,
    )
    done_ids = common.load_checkpoint_ids(ctx.pred_out)
    pending = [r for r in records if str(r["quote_id"]) not in done_ids]
    print(
        f"[{stem}] Total={len(records)} AlreadyDone={len(done_ids)} Pending={len(pending)}",
        flush=True,
    )
    if args.dry_run:
        _describe_dry_run(ctx, pending)
        return False
    if _execute_pending_quotes(ctx, pending):
        return True
    if _should_evaluate_run(args):
        _evaluate_run(ctx, records)
    return False


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if args.delay < 0:
        parser.error("--delay must be >= 0")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be > 0")
    if args.thinking_budget < 0:
        parser.error("--thinking-budget must be >= 0")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Cohere Trial API models on quotes.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Cohere v2 Chat model IDs.",
    )
    parser.add_argument(
        "--mode",
        choices=("vision", "text", "auto"),
        default="auto",
        help="Input mode: vision (page JPEGs for PDFs), text (DocIntel cache), or auto.",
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
    parser.add_argument("--page-cache", type=Path, default=DEFAULT_PAGE_CACHE)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "runs" / "real_world" / "cohere",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--delay", type=float, default=3.5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--thinking-budget", type=int, default=4096)
    parser.add_argument("--tag-suffix", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--eval-subset", action="store_true")
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    return args


def main(argv: list[str] | None = None) -> None:
    _load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    api_key = os.environ.get("COHERE_API_KEY", "").strip()
    if not api_key and not args.dry_run:
        raise RuntimeError("Missing COHERE_API_KEY in .env")

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    md_cache = _load_markdown_cache(args.md_cache)
    records = _select_records(args.manifest, args.subset, args.limit)
    print(f"[Cohere] Loaded {len(md_cache)} cached DocIntel Markdown entries.", flush=True)

    runner = _RunnerConfig(args=args, md_cache=md_cache, api_key=api_key, state=_RunState())
    for model in args.models:
        if _run_model(model, records, runner):
            break
    print(f"[Cohere] Total API calls made: {runner.state.api_calls}", flush=True)


if __name__ == "__main__":
    main()
