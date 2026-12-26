"""Google AI Studio (Gemini API) benchmark runner (resumable, native PDF + text)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "kaggle"))
import common  # noqa: E402

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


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


def _build_parts(rec: dict[str, Any], data_dir: Path, *, use_native_pdf: bool) -> list[dict[str, Any]]:
    prompt = common.build_extraction_prompt(
        po_number=str(rec.get("po_number", "")),
        company_name=str(rec.get("vendor_name", "")),
    )
    qpath = data_dir / rec["file_path"]
    if use_native_pdf and qpath.suffix.lower() == ".pdf":
        pdf_b64 = base64.b64encode(qpath.read_bytes()).decode("utf-8")
        return [
            {"inline_data": {"mime_type": "application/pdf", "data": pdf_b64}},
            {"text": prompt},
        ]
    plain_text = common.extract_plain_text(qpath, str(rec.get("archetype", "")))
    return [{"text": f"{prompt}\n\n--- SOURCE DOCUMENT ---\n{plain_text[:48_000]}"}]


def _extract_gemini_text(body: dict[str, Any]) -> str:
    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and not p.get("thought")]
    return "\n".join(t for t in texts if t).strip()


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when Google AI Studio returns a daily free-tier 429 quota error."""


def _is_daily_quota_error(status_code: int, body_text: str) -> bool:
    if status_code != 429:
        return False
    lowered = body_text.lower()
    return (
        "generate_content_free_tier_requests" in lowered
        or "generaterequestsperdayperprojectpermodel" in lowered
        or "perday" in lowered
    )


def _call_gemini(
    session: requests.Session,
    api_key: str,
    model: str,
    parts: list[dict[str, Any]],
    *,
    max_tokens: int,
    thinking_level: str,
) -> tuple[str, dict[str, Any]]:
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    gen_cfg: dict[str, Any] = {
        "maxOutputTokens": max_tokens,
        "responseMimeType": "application/json",
    }
    if thinking_level and thinking_level != "default":
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    for attempt in range(6):
        resp = session.post(url, params={"key": api_key}, json=payload, timeout=180)
        if resp.status_code == 200:
            body = resp.json()
            return _extract_gemini_text(body), body.get("usageMetadata", {})
        if _is_daily_quota_error(resp.status_code, resp.text):
            raise DailyQuotaExhaustedError(
                f"Gemini {model} daily quota exhausted (429): {resp.text[:300]}"
            )
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 5:
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(15 * (attempt + 1), 65)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"Gemini {model} error ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError(f"Exhausted retries for Gemini model {model}.")


def _model_slug(model: str) -> str:
    leaf = model.split("/")[-1].removeprefix("gemini-")
    return leaf.replace(".", "_").replace("-", "_").lower()


def _select_records(manifest_path: Path, subset: str, limit: int) -> list[dict[str, Any]]:
    records = common.load_jsonl(manifest_path)
    if subset == "variance":
        var_ids = common.load_variance_ids(REPO_ROOT / "benchmarks")
        records = [r for r in records if r["quote_id"] in var_ids]
    if limit > 0:
        records = records[:limit]
    return records


def _run_one_quote(
    session: requests.Session,
    rec: dict[str, Any],
    data_dir: Path,
    api_key: str,
    model: str,
    *,
    args: argparse.Namespace,
    contender_tag: str,
) -> dict[str, Any]:
    parts = _build_parts(rec, data_dir, use_native_pdf=not args.text_only)
    t0 = time.perf_counter()
    usage: dict[str, Any] = {}
    try:
        raw_text, usage = _call_gemini(
            session,
            api_key,
            model,
            parts,
            max_tokens=args.max_tokens,
            thinking_level=args.thinking_level,
        )
        parsed: Any = common.parse_model_json(raw_text)
    except DailyQuotaExhaustedError:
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


def _run_model(
    model: str,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    api_key: str,
) -> None:
    parts = [f"contender_gemini_{_model_slug(model)}"]
    if args.text_only:
        parts.append("text")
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
    session = requests.Session()
    last_start = 0.0
    for idx, rec in enumerate(pending, start=1):
        elapsed = time.perf_counter() - last_start
        if last_start > 0 and elapsed < args.min_interval:
            time.sleep(args.min_interval - elapsed)
        last_start = time.perf_counter()
        try:
            result = _run_one_quote(
                session, rec, data_dir, api_key, model, args=args, contender_tag=contender_tag
            )
        except DailyQuotaExhaustedError as exc:
            print(
                f"[{stem}] Daily quota exhausted; stopping cleanly after {idx - 1}/{len(pending)} pending: {exc}",
                flush=True,
            )
            return
        common.append_jsonl(pred_out, [result])
        status = "ERR" if isinstance(result["raw_output"], str) and result["raw_output"].startswith("ERROR:") else "OK"
        print(
            f"[{stem}] {idx}/{len(pending)} {rec['quote_id']} ({status}, {result['latency_s']:.2f}s)",
            flush=True,
        )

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Google AI Studio Gemini models on quotes.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-helium"],
        help="Gemini API model IDs.",
    )
    parser.add_argument("--subset", choices=("all", "variance"), default="all")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "data" / "real_world" / "manifest.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "runs" / "real_world" / "gemini",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--min-interval", type=float, default=12.5)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--tag-suffix", default="")
    parser.add_argument("--eval-subset", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    _load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")

    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = _select_records(args.manifest, args.subset, args.limit)
    for model in args.models:
        _run_model(model, records, args, api_key)


if __name__ == "__main__":
    main()
