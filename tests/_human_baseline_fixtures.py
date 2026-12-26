"""Shared fixture builders for human baseline unit tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.human_baseline.server import SessionState, load_or_init_session


@dataclass(frozen=True)
class RemoteSubmissionSpec:
    """Parameters for constructing a synthetic remote baseline submission."""

    pid: str
    quote_id: str
    active_s: float
    cost_price: str = "10.50"
    amount: str = "21.00"
    qty: str = "2"
    shipping: Any = "15.00"
    typed_chars: int = 20
    pasted_chars: int = 10
    use_json_aliases: bool = False


def make_manifest_record(
    quote_id: str, archetype: str, po_number: str = "PO-1001"
) -> dict[str, Any]:
    """Return a minimal valid manifest record for human-baseline tests."""
    return {
        "quote_id": quote_id,
        "split": "real_world",
        "archetype": archetype,
        "file_path": f"quotes/{quote_id}.txt",
        "vendor_name": "Acme Industrial",
        "po_number": po_number,
        "quote_number": "Q-999",
        "template_id": "tpl_01",
        "edge_cases": {
            "has_freight_tax": True,
            "blank_pr": True,
            "has_split_shipment": False,
            "has_math_expr": False,
            "has_math_like_mpn": False,
            "has_formula_injection": False,
        },
        "split_shipment_mpns": [],
        "freight_tax_labels": ["Freight"],
        "ground_truth": {
            "shipping_cost": 15.0,
            "items": [
                {
                    "Line Item": "1",
                    "Customer/Project": "",
                    "Custom WBS Task": "",
                    "PO": po_number,
                    "PR #": "",
                    "Manufacturer Part Number": "MPN-100",
                    "Item Description": "Steel Bracket",
                    "Qty": 2,
                    "Cost Price": 10.5,
                    "Amount": 21.0,
                    "Confidence Score": 1.0,
                }
            ],
        },
        "sha256": "deadbeef",
    }


def init_single_quote_session(
    tmp_path: Path, quote_id: str, text: str, output_name: str = "run"
) -> SessionState:
    """Create a one-quote manifest and initialize a session state for it."""
    quotes_dir = tmp_path / "quotes"
    quotes_dir.mkdir(exist_ok=True)
    rec = make_manifest_record(quote_id, "email_txt")
    (quotes_dir / f"{quote_id}.txt").write_text(text, encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return load_or_init_session(
        manifest_path=manifest_path,
        output_dir=tmp_path / output_name,
        participant_id="P1",
        n_per_archetype=1,
        seed=2027,
        hourly_wage_usd=28.0,
        quote_ids=[quote_id],
    )


def build_export_test_manifest(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Write a three-quote fixture manifest (PDF, TXT, HTML) for export tests."""
    quotes_dir = tmp_path / "quotes"
    quotes_dir.mkdir(parents=True, exist_ok=True)
    (quotes_dir / "q_pdf_1.pdf").write_bytes(b"%PDF-1.4\n%mock pdf\n")
    (quotes_dir / "q_txt_1.txt").write_text("Plain text quote body", encoding="utf-8")
    (quotes_dir / "q_html_1.html").write_text(
        "<html><body><script>alert(1)</script><p>HTML Quote Body</p></body></html>",
        encoding="utf-8",
    )

    records = [
        {
            **make_manifest_record("q_pdf_1", "digital_pdf", po_number="PO-901"),
            "file_path": "quotes/q_pdf_1.pdf",
            "vendor_name": "Secret Vendor Alpha",
            "sha256": "a" * 64,
        },
        {
            **make_manifest_record("q_txt_1", "email_txt", po_number="PO-902"),
            "file_path": "quotes/q_txt_1.txt",
            "vendor_name": "Secret Vendor Beta",
            "sha256": "b" * 64,
        },
        {
            **make_manifest_record("q_html_1", "html_xls", po_number="PO-903"),
            "file_path": "quotes/q_html_1.html",
            "vendor_name": "Secret Vendor Gamma",
            "sha256": "c" * 64,
        },
    ]
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return manifest_path, records


def make_remote_sub(spec: RemoteSubmissionSpec) -> dict[str, Any]:
    """Build a synthetic remote submission payload from a spec object."""
    items = [
        {
            "Line Item": "1",
            "PR #": "",
            "Manufacturer Part Number": "MPN-100",
            "Item Description": "Steel Bracket",
            "Qty": spec.qty,
            "Cost Price": spec.cost_price,
            "Amount": spec.amount,
            "Confidence Score": "1.0",
        }
    ]
    tel = {
        "active_time_s": spec.active_s,
        "wall_time_s": spec.active_s,
        "paused_time_s": 0.0,
        "keystrokes": spec.typed_chars + 2,
        "backspaces": 2,
        "typed_chars": spec.typed_chars,
        "pasted_chars": spec.pasted_chars,
        "paste_events": 1 if spec.pasted_chars else 0,
        "per_field_stats": {
            "Amount": {
                "dwell_time_s": 10.0,
                "keystrokes": 6,
                "backspaces": 1,
                "typed_chars": spec.typed_chars,
                "pasted_chars": spec.pasted_chars,
            }
        },
    }
    if spec.use_json_aliases:
        return {
            "participant_id": spec.pid,
            "quote_id": spec.quote_id,
            "shipping_cost": spec.shipping,
            "items_json": json.dumps(items),
            "telemetry_json": json.dumps(tel),
        }
    return {
        "participant_id": spec.pid,
        "quote_id": spec.quote_id,
        "shipping_cost_raw": spec.shipping,
        "items": items,
        "telemetry": tel,
    }
