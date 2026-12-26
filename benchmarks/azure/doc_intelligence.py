"""Azure AI Document Intelligence runner (prebuilt-invoice baseline + Markdown OCR cache)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "kaggle"))
import common  # noqa: E402

DEFAULT_ENDPOINT = "https://automated-coder-resource.cognitiveservices.azure.com"
DEFAULT_RG = "rg-mason.mtc.carter-2464"
DEFAULT_ACCOUNT = "automated-coder-resource"
DOC_INTEL_API_VERSION = "2024-11-30"


def resolve_azure_key(rg: str, account: str) -> str:
    """Resolve Azure Cognitive Services key from env or local az CLI."""
    env_key = os.environ.get("AZURE_AI_KEY", "").strip()
    if env_key:
        return env_key
    env = os.environ.copy()
    env.setdefault("HOME", "/Users/bluethirty4u")
    env["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{env.get('PATH', '')}"
    out = subprocess.check_output(
        [
            "az",
            "cognitiveservices",
            "account",
            "keys",
            "list",
            "-g",
            rg,
            "-n",
            account,
            "--query",
            "key1",
            "-o",
            "tsv",
        ],
        env=env,
        text=True,
    )
    return out.strip()


def _submit_analyze(
    session: requests.Session,
    endpoint: str,
    api_key: str,
    model_id: str,
    pdf_bytes: bytes,
    *,
    markdown: bool,
) -> str:
    base = endpoint.rstrip("/")
    url = f"{base}/documentintelligence/documentModels/{model_id}:analyze"
    params: dict[str, str] = {"api-version": DOC_INTEL_API_VERSION}
    if markdown:
        params["outputContentFormat"] = "markdown"
    headers = {
        "Ocp-Apim-Subscription-Key": api_key,
        "Content-Type": "application/pdf",
    }
    for attempt in range(5):
        resp = session.post(url, params=params, headers=headers, data=pdf_bytes, timeout=60)
        if resp.status_code == 202:
            op_loc = resp.headers.get("Operation-Location") or resp.headers.get("operation-location")
            if not op_loc:
                raise RuntimeError("Missing Operation-Location header from Document Intelligence.")
            return op_loc
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 4:
            time.sleep(min(2**attempt, 15))
            continue
        raise RuntimeError(f"Analyze submit failed ({resp.status_code}): {resp.text[:300]}")
    raise RuntimeError("Exhausted retries submitting Document Intelligence analyze job.")


def _poll_analyze(session: requests.Session, op_url: str, api_key: str) -> dict[str, Any]:
    headers = {"Ocp-Apim-Subscription-Key": api_key}
    for _ in range(90):
        resp = session.get(op_url, headers=headers, timeout=30)
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(2.0)
            continue
        resp.raise_for_status()
        body = resp.json()
        status = str(body.get("status", "")).lower()
        if status == "succeeded":
            return body.get("analyzeResult", {})
        if status in ("failed", "canceled"):
            raise RuntimeError(f"Document Intelligence job {status}: {body.get('error')}")
        time.sleep(1.0)
    raise TimeoutError("Timed out polling Azure Document Intelligence operation.")


def _field_val(field_obj: dict[str, Any] | None) -> Any:
    if not isinstance(field_obj, dict):
        return None
    for key in ("valueString", "valueNumber", "valueInteger"):
        if key in field_obj:
            return field_obj[key]
    currency = field_obj.get("valueCurrency")
    if isinstance(currency, dict) and "amount" in currency:
        return currency["amount"]
    return field_obj.get("content")


def _extract_invoice_order(analyze_result: dict[str, Any], po_number: str) -> dict[str, Any]:
    """Map Azure prebuilt-invoice AnalyzeResult fields into OrderOutput JSON."""
    docs = analyze_result.get("documents") or []
    fields = docs[0].get("fields", {}) if docs else {}
    shipping = _field_val(fields.get("ShippingCost"))
    raw_items = (fields.get("Items") or {}).get("valueArray") or []

    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_items, start=1):
        obj = entry.get("valueObject") or {}
        qty = _field_val(obj.get("Quantity"))
        unit_price = _field_val(obj.get("UnitPrice"))
        amount = _field_val(obj.get("Amount"))
        desc = str(_field_val(obj.get("Description")) or "").strip()
        mpn = str(_field_val(obj.get("ProductCode")) or "").strip()
        conf = float(entry.get("confidence", 0.9))
        items.append({
            "Line Item": str(idx),
            "Customer/Project": "",
            "Custom WBS Task": "",
            "PO": po_number,
            "PR #": "",
            "Manufacturer Part Number": mpn,
            "Item Description": desc,
            "Qty": 1.0 if qty is None else qty,
            "Cost Price": 0.0 if unit_price is None else unit_price,
            "Amount": 0.0 if amount is None else amount,
            "Confidence Score": round(conf, 4),
        })
    return {"shipping_cost": shipping, "items": items}


def _process_one_quote(
    rec: dict[str, Any],
    data_dir: Path,
    endpoint: str,
    api_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    qid = rec["quote_id"]
    archetype = rec["archetype"]
    qpath = data_dir / rec["file_path"]
    po_number = str(rec.get("po_number", ""))
    t0 = time.perf_counter()

    if qpath.suffix.lower() != ".pdf":
        plain = common.extract_plain_text(qpath, archetype)
        elapsed = round(time.perf_counter() - t0, 4)
        md_rec = {"quote_id": qid, "archetype": archetype, "source": "local_text", "markdown": plain}
        pred_rec = {
            "quote_id": qid,
            "contender": "azure_prebuilt_invoice",
            "latency_s": elapsed,
            "raw_output": {"shipping_cost": None, "items": []},
        }
        return md_rec, pred_rec

    session = requests.Session()
    pdf_bytes = qpath.read_bytes()
    try:
        op_url = _submit_analyze(
            session, endpoint, api_key, "prebuilt-invoice", pdf_bytes, markdown=True
        )
        result = _poll_analyze(session, op_url, api_key)
        markdown = str(result.get("content", ""))
        order_json: Any = _extract_invoice_order(result, po_number)
    except Exception as exc:
        markdown = common.extract_plain_text(qpath, archetype)
        order_json = f"ERROR: {exc}"

    elapsed = round(time.perf_counter() - t0, 4)
    md_rec = {
        "quote_id": qid,
        "archetype": archetype,
        "source": "azure_doc_intel",
        "markdown": markdown,
    }
    pred_rec = {
        "quote_id": qid,
        "contender": "azure_prebuilt_invoice",
        "latency_s": elapsed,
        "raw_output": order_json,
    }
    return md_rec, pred_rec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Azure Document Intelligence on test quotes.")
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
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="Limit to first N quotes (0 = all).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    api_key = resolve_azure_key(args.rg, args.account)
    records = common.load_jsonl(args.manifest)
    if args.limit > 0:
        records = records[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_out = args.out_dir / "doc_intel_markdown.jsonl"
    pred_out = args.out_dir / "contender_azure_doc_intel_predictions.jsonl"
    done_ids = common.load_checkpoint_ids(pred_out)
    pending = [r for r in records if r["quote_id"] not in done_ids]
    print(f"[DocIntel] Total={len(records)} AlreadyDone={len(done_ids)} Pending={len(pending)}")

    data_dir = args.manifest.parent
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_process_one_quote, rec, data_dir, args.endpoint, api_key): rec[
                    "quote_id"
                ]
                for rec in pending
            }
            completed = 0
            for fut in as_completed(futures):
                md_rec, pred_rec = fut.result()
                common.append_jsonl(md_out, [md_rec])
                common.append_jsonl(pred_out, [pred_rec])
                completed += 1
                if completed % 25 == 0 or completed == len(pending):
                    print(f"[DocIntel] {completed}/{len(pending)} finished", flush=True)

    if args.limit == 0:
        eval_out = args.out_dir / "contender_azure_doc_intel_eval.json"
        common.run_evaluate_script(REPO_ROOT / "benchmarks", args.manifest, pred_out, eval_out)
        print(f"[DocIntel] Wrote evaluation summary to {eval_out}")


if __name__ == "__main__":
    main()
