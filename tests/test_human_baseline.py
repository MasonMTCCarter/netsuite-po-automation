"""Unit tests for the timed, blinded H1 human manual baseline harness."""

from __future__ import annotations

import json
import socket
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from benchmarks.human_baseline import order_subset_for_participant as exported_order_fn
from benchmarks.human_baseline.export_public_pack import (
    ALLOWED_QUOTE_KEYS,
    assert_strictly_blinded,
    export_public_pack,
)
from benchmarks.human_baseline.preview import render_quote_preview
from benchmarks.human_baseline.pull_and_score import (
    compute_inter_annotator_agreement,
    pull_and_score,
)
from benchmarks.human_baseline.server import BaselineHTTPServer, load_or_init_session
from benchmarks.human_baseline.subset import (
    ARCHETYPE_ORDER,
    aggregate_telemetry,
    blind_quote_metadata,
    build_prediction_record,
    order_subset_for_participant,
    parse_numeric_or_raw,
    select_stratified_subset,
)


def _make_manifest_record(quote_id: str, archetype: str, po_number: str = "PO-1001") -> dict[str, Any]:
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


def test_select_stratified_subset_is_deterministic_and_balanced() -> None:
    manifest = [
        _make_manifest_record(f"q_{arch}_{idx}", arch)
        for arch in ARCHETYPE_ORDER
        for idx in range(4)
    ]

    sub1 = select_stratified_subset(manifest, n_per_archetype=2, seed=2027)
    sub2 = select_stratified_subset(list(reversed(manifest)), n_per_archetype=2, seed=2027)

    assert [r["quote_id"] for r in sub1] == [r["quote_id"] for r in sub2]
    assert len(sub1) == 10
    counts = Counter(r["archetype"] for r in sub1)
    assert all(counts[arch] == 2 for arch in ARCHETYPE_ORDER)


def test_blind_quote_metadata_strips_ground_truth_and_hints() -> None:
    rec = _make_manifest_record("q_01", "digital_pdf", po_number="PO-2027")
    blind = blind_quote_metadata(rec, index=1, total=10)

    assert blind["quote_id"] == "q_01"
    assert blind["po_number"] == "PO-2027"
    assert blind["file_ext"] == ".txt"
    for forbidden in ("ground_truth", "edge_cases", "vendor_name", "freight_tax_labels", "split_shipment_mpns"):
        assert forbidden not in blind


def test_parse_numeric_or_raw_preserves_human_formatting_typos() -> None:
    assert parse_numeric_or_raw("12.50") == 12.5
    assert parse_numeric_or_raw(".39") == 0.39
    assert parse_numeric_or_raw("-.39") == -0.39
    assert parse_numeric_or_raw("5", prefer_int=True) == 5
    assert parse_numeric_or_raw("$12.50") == "$12.50"
    assert parse_numeric_or_raw("=2*5") == "=2*5"
    assert parse_numeric_or_raw("") == ""


def test_session_submission_checkpoint_resume_and_evaluate_scoring(tmp_path: Path) -> None:
    quotes_dir = tmp_path / "quotes"
    quotes_dir.mkdir()
    records = [
        _make_manifest_record("q_clean", "digital_pdf", po_number="PO-1001"),
        _make_manifest_record("q_typo", "email_txt", po_number="PO-1002"),
    ]
    for rec in records:
        (quotes_dir / f"{rec['quote_id']}.txt").write_text("Vendor Quote Sample", encoding="utf-8")

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    out_dir = tmp_path / "run_h1"

    state = load_or_init_session(
        manifest_path=manifest_path,
        output_dir=out_dir,
        participant_id="P1",
        n_per_archetype=1,
        seed=2027,
        hourly_wage_usd=30.0,
        quote_ids=["q_clean", "q_typo"],
    )

    # First quote: clean manual entry matching ground truth
    status1 = state.record_submission(
        {
            "quote_id": "q_clean",
            "shipping_cost": "15.00",
            "items": [
                {
                    "Line Item": "1",
                    "PR #": "",
                    "Manufacturer Part Number": "MPN-100",
                    "Item Description": "Steel Bracket",
                    "Qty": "2",
                    "Cost Price": "10.50",
                    "Amount": "21.00",
                    "Confidence Score": "1.0",
                }
            ],
            "telemetry": {
                "wall_time_s": 50.0,
                "active_time_s": 40.0,
                "paused_time_s": 10.0,
                "pause_count": 1,
                "time_to_first_input_s": 4.2,
                "keystrokes": 60,
                "backspaces": 6,
                "typed_chars": 40,
                "pasted_chars": 20,
                "paste_events": 1,
                "row_adds": 0,
                "row_deletes": 0,
                "focus_blur_count": 0,
                "external_open_count": 0,
                "used_auto_calc": False,
                "per_field_edit_counts": {"Manufacturer Part Number": 7, "Amount": 5},
                "per_field_stats": {
                    "Manufacturer Part Number": {
                        "dwell_time_s": 12.0,
                        "focus_entries": 2,
                        "edit_count": 7,
                        "keystrokes": 20,
                        "backspaces": 2,
                        "typed_chars": 10,
                        "pasted_chars": 20,
                        "paste_events": 1,
                    },
                    "Amount": {
                        "dwell_time_s": 8.0,
                        "focus_entries": 1,
                        "edit_count": 5,
                        "keystrokes": 10,
                        "backspaces": 0,
                        "typed_chars": 10,
                        "pasted_chars": 0,
                        "paste_events": 0,
                    },
                },
                "difficulty_1_to_5": 2,
                "notes": "Clean quote",
            },
        }
    )
    assert status1["completed"] == 1
    assert status1["current_quote"]["quote_id"] == "q_typo"

    # Simulate restart/resume from disk
    resumed = load_or_init_session(
        manifest_path=manifest_path,
        output_dir=out_dir,
        participant_id="P1",
        n_per_archetype=1,
        seed=2027,
        hourly_wage_usd=30.0,
    )
    assert resumed.completed_ids == {"q_clean"}
    assert resumed.next_pending()[1]["quote_id"] == "q_typo"

    # Second quote: human makes an arithmetic typo (Amount = 25.00 instead of 21.00)
    # Raw validity should fail, while hybrid pipeline recalculates Qty * Cost Price -> 21.00!
    status2 = resumed.record_submission(
        {
            "quote_id": "q_typo",
            "shipping_cost": "15.00",
            "items": [
                {
                    "Line Item": "1",
                    "PR #": "",
                    "Manufacturer Part Number": "MPN-100",
                    "Item Description": "Steel Bracket",
                    "Qty": "2",
                    "Cost Price": "10.50",
                    "Amount": "25.00",
                    "Confidence Score": "0.7",
                }
            ],
            "telemetry": {
                "wall_time_s": 80.0,
                "active_time_s": 80.0,
                "paused_time_s": 0.0,
                "pause_count": 0,
                "time_to_first_input_s": 6.0,
                "keystrokes": 100,
                "backspaces": 14,
                "typed_chars": 60,
                "pasted_chars": 0,
                "paste_events": 0,
                "row_adds": 1,
                "row_deletes": 1,
                "focus_blur_count": 2,
                "external_open_count": 1,
                "used_auto_calc": False,
                "per_field_edit_counts": {"Amount": 6},
                "per_field_stats": {
                    "Amount": {
                        "dwell_time_s": 20.0,
                        "focus_entries": 2,
                        "edit_count": 6,
                        "keystrokes": 20,
                        "backspaces": 4,
                        "typed_chars": 15,
                        "pasted_chars": 0,
                        "paste_events": 0,
                    }
                },
                "difficulty_1_to_5": 4,
                "notes": "Math typo test",
            },
        }
    )
    assert status2["done"] is True

    summary = resumed.compute_score()
    eval_overall = summary["evaluation"]["overall"]
    tel_overall = summary["telemetry"]["overall"]

    # Raw validity = 50% (q_clean passes, q_typo fails math); post-hybrid = 100% -> +50% lift!
    assert eval_overall["hybrid_ablation"]["raw_schema_pass_rate"] == 0.5
    assert eval_overall["hybrid_ablation"]["post_hybrid_validity_rate"] == 1.0
    assert eval_overall["hybrid_ablation"]["lift"] == 0.5
    assert eval_overall["fields"]["Manufacturer Part Number"]["f1"] == 1.0
    assert eval_overall["pr_hallucination_rate"] == 0.0

    # Telemetry, pasted/typed ratios, per-field stats & ROI economics
    assert tel_overall["timing"]["total_active_time_s"] == 120.0
    assert tel_overall["timing"]["mean_active_time_s"] == 60.0
    assert tel_overall["timing"]["quotes_per_hour"] == 60.0
    assert tel_overall["interaction"]["total_keystrokes"] == 160
    assert tel_overall["interaction"]["backspace_rate"] == 0.125
    assert tel_overall["interaction"]["total_typed_chars"] == 100
    assert tel_overall["interaction"]["total_pasted_chars"] == 20
    assert tel_overall["interaction"]["pasted_char_ratio"] == round(20 / 120, 4)
    assert tel_overall["interaction"]["typed_char_ratio"] == round(100 / 120, 4)
    assert tel_overall["per_field_stats"]["Amount"]["total_dwell_time_s"] == 28.0
    assert tel_overall["per_field_stats"]["Amount"]["dwell_share"] == 0.7
    assert tel_overall["per_field_stats"]["Manufacturer Part Number"]["pasted_char_ratio"] == round(20 / 30, 4)
    assert tel_overall["labor_economics"]["estimated_cost_per_quote_usd"] == 0.5
    assert (out_dir / "h1_eval_report.json").exists()
    assert (out_dir / "h1_summary.json").exists()


def test_build_prediction_record_and_preview_text(tmp_path: Path) -> None:
    pred = build_prediction_record(
        quote_id="q_1",
        po_number="PO-555",
        shipping_cost="",
        items=[{"Line Item": "1", "Manufacturer Part Number": "ABC", "Qty": "3", "Cost Price": "4.00", "Amount": "12.00"}],
        active_time_s=33.5,
        wall_time_s=35.0,
        participant_id="P1",
    )
    assert pred["latency_s"] == 33.5
    assert pred["raw_output"]["shipping_cost"] is None
    assert pred["raw_output"]["items"][0]["PO"] == "PO-555"

    txt_file = tmp_path / "quote.txt"
    txt_file.write_text("Line 1: ABC Qty 3", encoding="utf-8")
    ctype, body = render_quote_preview(txt_file)
    assert ctype.startswith("text/html")
    assert b"Line 1: ABC Qty 3" in body

    agg = aggregate_telemetry([], hourly_wage_usd=28.0)
    assert agg["overall"]["quotes_completed"] == 0


_XSS_HTML_PAYLOAD = """<!DOCTYPE html>
<html>
<head><title>Quote</title></head>
<body>
  <script>alert('xss1')</script>
  <img src="x" onerror="alert('xss2')">
  <a href="javascript:alert('xss3')">Click</a>
  <div style="background:url(javascript:alert('xss4'))">Safe Cell</div>
  <svg>
    <animate attributeName="href" values="javascript:alert('xss5')"/>
    <foreignObject><script>alert('xss6')</script></foreignObject>
  </svg>
</body>
</html>
"""


@pytest.mark.parametrize(
    ("filename", "prefix"),
    [("quote.html", b""), ("quote_disguised.xls", b"\xef\xbb\xbf")],
)
def test_preview_sanitizes_xss_in_html_and_bom_xls(
    tmp_path: Path, filename: str, prefix: bytes
) -> None:
    target = tmp_path / filename
    target.write_bytes(prefix + _XSS_HTML_PAYLOAD.encode("utf-8"))

    ctype, body = render_quote_preview(target)
    rendered = body.decode("utf-8")
    lowered = rendered.lower()

    assert ctype == "text/html; charset=utf-8"
    assert "content-security-policy" in lowered
    assert "default-src 'none'" in lowered
    for dangerous in ("<script", "onerror", "javascript:", "<animate", "<foreignobject"):
        assert dangerous not in lowered
    assert "Safe Cell" in rendered
    assert "Click" in rendered


def test_order_subset_for_participant_deterministic_and_distinct() -> None:
    manifest = [
        _make_manifest_record(f"q_{arch}_{idx}", arch)
        for arch in ARCHETYPE_ORDER
        for idx in range(4)
    ]
    subset = select_stratified_subset(manifest, n_per_archetype=2, seed=2027)
    base_ids = [r["quote_id"] for r in subset]

    order_a1 = [r["quote_id"] for r in exported_order_fn(subset, "participant-alpha", seed=2027)]
    order_a2 = [
        r["quote_id"] for r in order_subset_for_participant(subset, "participant-alpha", seed=2027)
    ]
    order_b = [
        r["quote_id"] for r in order_subset_for_participant(subset, "participant-beta", seed=2027)
    ]

    assert order_a1 == order_a2
    assert order_a1 != order_b
    assert set(order_a1) == set(base_ids)
    assert set(order_b) == set(base_ids)
    assert len(order_a1) == 10


@pytest.mark.parametrize(("typed", "pasted"), [(2, 1), (6, 1), (1, 2), (5, 2), (0, 0)])
def test_pasted_and_typed_ratios_sum_to_one(tmp_path: Path, typed: int, pasted: int) -> None:
    quotes_dir = tmp_path / "quotes"
    quotes_dir.mkdir()
    rec = _make_manifest_record("q_ratio", "digital_pdf", po_number="PO-300")
    (quotes_dir / "q_ratio.txt").write_text("Ratio test", encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    out_dir = tmp_path / f"run_{typed}_{pasted}"

    state = load_or_init_session(
        manifest_path=manifest_path,
        output_dir=out_dir,
        participant_id="P_ratio",
        n_per_archetype=1,
        seed=2027,
        hourly_wage_usd=28.0,
        quote_ids=["q_ratio"],
    )
    state.record_submission(
        {
            "quote_id": "q_ratio",
            "shipping_cost": "15.00",
            "items": [
                {
                    "Line Item": "1",
                    "Manufacturer Part Number": "MPN-100",
                    "Item Description": "Steel Bracket",
                    "Qty": "2",
                    "Cost Price": "10.50",
                    "Amount": "21.00",
                }
            ],
            "telemetry": {
                "active_time_s": 25.0,
                "wall_time_s": 25.0,
                "typed_chars": typed,
                "pasted_chars": pasted,
                "per_field_stats": {
                    "Amount": {
                        "dwell_time_s": 10.0,
                        "typed_chars": typed,
                        "pasted_chars": pasted,
                    }
                },
            },
        }
    )

    tel_line = json.loads(state.telemetry_path.read_text(encoding="utf-8").strip())
    summary = state.compute_score()
    inter = summary["telemetry"]["overall"]["interaction"]
    field_stats = summary["telemetry"]["overall"]["per_field_stats"]["Amount"]

    if typed + pasted > 0:
        assert tel_line["pasted_char_ratio"] + tel_line["typed_char_ratio"] == pytest.approx(1.0)
        assert inter["pasted_char_ratio"] + inter["typed_char_ratio"] == pytest.approx(1.0)
        assert (
            field_stats["pasted_char_ratio"] + field_stats["typed_char_ratio"]
            == pytest.approx(1.0)
        )
    else:
        assert tel_line["pasted_char_ratio"] == 0.0
        assert tel_line["typed_char_ratio"] == 0.0
        assert inter["pasted_char_ratio"] == 0.0
        assert inter["typed_char_ratio"] == 0.0


def test_server_resolve_quote_file_blocks_path_traversal(tmp_path: Path) -> None:
    (tmp_path / "secret_outside.txt").write_text("do not read", encoding="utf-8")
    data_dir = tmp_path / "data"
    (data_dir / "quotes").mkdir(parents=True)
    (data_dir / "quotes" / "q_ok.txt").write_text("ok quote", encoding="utf-8")

    rec_ok = _make_manifest_record("q_ok", "email_txt")
    rec_escape = _make_manifest_record("q_escape", "email_txt")
    rec_escape["file_path"] = "../secret_outside.txt"

    manifest_path = data_dir / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps(rec_ok) + "\n" + json.dumps(rec_escape) + "\n", encoding="utf-8"
    )
    state = load_or_init_session(
        manifest_path=manifest_path,
        output_dir=tmp_path / "run",
        participant_id="P1",
        n_per_archetype=1,
        seed=2027,
        hourly_wage_usd=28.0,
        quote_ids=["q_ok", "q_escape"],
    )

    assert state.resolve_quote_file("q_escape") is None
    resolved_ok = state.resolve_quote_file("q_ok")
    assert resolved_ok is not None and resolved_ok.name == "q_ok.txt"


def _raw_http_post(port: int, path: str, headers: dict[str, str], body: bytes = b"") -> int:
    header_lines = [f"POST {path} HTTP/1.1", f"Host: 127.0.0.1:{port}", "Connection: close"]
    header_lines.extend(f"{k}: {v}" for k, v in headers.items())
    raw_req = ("\r\n".join(header_lines) + "\r\n\r\n").encode("ascii") + body
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_req)
        chunks: list[bytes] = []
        while data := sock.recv(4096):
            chunks.append(data)
    status_line = b"".join(chunks).split(b"\r\n", 1)[0].decode("ascii")
    return int(status_line.split()[1])


def test_server_http_read_json_body_content_length_guards(tmp_path: Path) -> None:
    quotes_dir = tmp_path / "quotes"
    quotes_dir.mkdir()
    rec = _make_manifest_record("q_http", "email_txt")
    (quotes_dir / "q_http.txt").write_text("HTTP test", encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    state = load_or_init_session(
        manifest_path=manifest_path,
        output_dir=tmp_path / "run_http",
        participant_id="P1",
        n_per_archetype=1,
        seed=2027,
        hourly_wage_usd=28.0,
        quote_ids=["q_http"],
    )
    server = BaselineHTTPServer(("127.0.0.1", 0), state)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port
        assert _raw_http_post(port, "/api/submit", {"Content-Length": "abc"}) == 400
        assert _raw_http_post(port, "/api/submit", {"Content-Length": "-5"}) == 400
        assert _raw_http_post(port, "/api/submit", {"Content-Length": str(3 * 1024 * 1024)}) == 413
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_server_record_submission_validation_and_non_finite_neutralization(
    tmp_path: Path,
) -> None:
    quotes_dir = tmp_path / "quotes"
    quotes_dir.mkdir()
    rec = _make_manifest_record("q_nf", "email_txt")
    (quotes_dir / "q_nf.txt").write_text("Non-finite test", encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    state = load_or_init_session(
        manifest_path=manifest_path,
        output_dir=tmp_path / "run_nf",
        participant_id="P1",
        n_per_archetype=1,
        seed=2027,
        hourly_wage_usd=28.0,
        quote_ids=["q_nf"],
    )

    with pytest.raises(ValueError, match="items"):
        state.record_submission({"quote_id": "q_nf", "items": "not-a-list"})
    with pytest.raises(ValueError, match="telemetry"):
        state.record_submission({"quote_id": "q_nf", "items": [], "telemetry": ["bad"]})
    with pytest.raises(ValueError, match="active_time_s"):
        state.record_submission(
            {"quote_id": "q_nf", "items": [], "telemetry": {"active_time_s": "nan"}}
        )
    with pytest.raises(ValueError, match="wall_time_s"):
        state.record_submission(
            {
                "quote_id": "q_nf",
                "items": [],
                "telemetry": {"active_time_s": 10.0, "wall_time_s": -1.0},
            }
        )

    status = state.record_submission(
        {
            "quote_id": "q_nf",
            "shipping_cost": "inf",
            "items": [
                {
                    "Line Item": "1",
                    "Manufacturer Part Number": "MPN-100",
                    "Item Description": "Steel Bracket",
                    "Qty": "nan",
                    "Cost Price": "inf",
                    "Amount": "-inf",
                }
            ],
            "telemetry": {"active_time_s": 12.0, "wall_time_s": 12.0},
        }
    )
    assert status["done"] is True
    pred_rec = json.loads(state.predictions_path.read_text(encoding="utf-8").strip())
    assert pred_rec["raw_output"]["shipping_cost"] == "nonfinite:inf"
    assert pred_rec["raw_output"]["items"][0]["Qty"] == "nonfinite:nan"
    assert pred_rec["raw_output"]["items"][0]["Amount"] == "nonfinite:-inf"

    summary = state.compute_score()
    assert summary["evaluation"]["overall"]["hybrid_ablation"]["raw_schema_pass_rate"] == 0.0


def _build_export_test_manifest(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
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
            **_make_manifest_record("q_pdf_1", "digital_pdf", po_number="PO-901"),
            "file_path": "quotes/q_pdf_1.pdf",
            "vendor_name": "Secret Vendor Alpha",
            "sha256": "a" * 64,
        },
        {
            **_make_manifest_record("q_txt_1", "email_txt", po_number="PO-902"),
            "file_path": "quotes/q_txt_1.txt",
            "vendor_name": "Secret Vendor Beta",
            "sha256": "b" * 64,
        },
        {
            **_make_manifest_record("q_html_1", "html_xls", po_number="PO-903"),
            "file_path": "quotes/q_html_1.html",
            "vendor_name": "Secret Vendor Gamma",
            "sha256": "c" * 64,
        },
    ]
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return manifest_path, records


def test_export_public_pack_generates_blinded_bundle_and_files(tmp_path: Path) -> None:
    manifest_path, records = _build_export_test_manifest(tmp_path / "src")
    out_dir = tmp_path / "public_pack"

    public_manifest = export_public_pack(
        manifest_path=manifest_path,
        out_dir=out_dir,
        n_per_archetype=0,
        seed=2027,
    )
    assert public_manifest["schema_version"] == 1
    assert public_manifest["total"] == 3

    manifest_text = (out_dir / "public_manifest.json").read_text(encoding="utf-8")
    assert "Secret Vendor" not in manifest_text
    assert ("a" * 64) not in manifest_text

    for q in public_manifest["quotes"]:
        assert set(q.keys()) == ALLOWED_QUOTE_KEYS
        preview_target = out_dir / q["preview_url"].lstrip("/")
        download_target = out_dir / q["download_url"].lstrip("/")
        assert preview_target.is_file() and preview_target.stat().st_size > 0
        assert download_target.is_file() and download_target.stat().st_size > 0

    assert (out_dir / "quotes" / "q_pdf_1.pdf").read_bytes().startswith(b"%PDF-1.4")
    rendered_html = (out_dir / "quotes" / "q_html_1.html").read_text(encoding="utf-8")
    assert "<script" not in rendered_html.lower()
    assert "HTML Quote Body" in rendered_html
    assert_strictly_blinded(out_dir, records)


def test_assert_strictly_blinded_raises_on_leaked_fields_or_sha256(tmp_path: Path) -> None:
    manifest_path, records = _build_export_test_manifest(tmp_path / "src")
    out_dir = tmp_path / "public_pack"
    export_public_pack(manifest_path=manifest_path, out_dir=out_dir, n_per_archetype=0, seed=2027)

    manifest_file = out_dir / "public_manifest.json"
    original_manifest = manifest_file.read_text(encoding="utf-8")

    for forbidden_key, val in (
        ("ground_truth", {"items": []}),
        ("vendor_name", "Leaked"),
        ("sha256", "deadbeef"),
    ):
        tampered = json.loads(original_manifest)
        tampered["quotes"][0][forbidden_key] = val
        manifest_file.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(AssertionError):
            assert_strictly_blinded(out_dir, records)

    manifest_file.write_text(original_manifest, encoding="utf-8")
    txt_preview = out_dir / "quotes" / "q_txt_1.html"
    txt_preview.write_text(txt_preview.read_text(encoding="utf-8") + ("b" * 64), encoding="utf-8")
    with pytest.raises(AssertionError, match="sha256"):
        assert_strictly_blinded(out_dir, records)


def _make_remote_sub(
    pid: str,
    quote_id: str,
    *,
    active_s: float,
    cost_price: str = "10.50",
    amount: str = "21.00",
    qty: str = "2",
    shipping: Any = "15.00",
    typed_chars: int = 20,
    pasted_chars: int = 10,
    use_json_aliases: bool = False,
) -> dict[str, Any]:
    items = [
        {
            "Line Item": "1",
            "PR #": "",
            "Manufacturer Part Number": "MPN-100",
            "Item Description": "Steel Bracket",
            "Qty": qty,
            "Cost Price": cost_price,
            "Amount": amount,
            "Confidence Score": "1.0",
        }
    ]
    tel = {
        "active_time_s": active_s,
        "wall_time_s": active_s,
        "paused_time_s": 0.0,
        "keystrokes": typed_chars + 2,
        "backspaces": 2,
        "typed_chars": typed_chars,
        "pasted_chars": pasted_chars,
        "paste_events": 1 if pasted_chars else 0,
        "per_field_stats": {
            "Amount": {
                "dwell_time_s": 10.0,
                "keystrokes": 6,
                "backspaces": 1,
                "typed_chars": typed_chars,
                "pasted_chars": pasted_chars,
            }
        },
    }
    if use_json_aliases:
        return {
            "participant_id": pid,
            "quote_id": quote_id,
            "shipping_cost": shipping,
            "items_json": json.dumps(items),
            "telemetry_json": json.dumps(tel),
        }
    return {
        "participant_id": pid,
        "quote_id": quote_id,
        "shipping_cost_raw": shipping,
        "items": items,
        "telemetry": tel,
    }


def test_pull_and_score_cohort_stats_agreement_and_junk_flags(tmp_path: Path) -> None:
    manifest_records = [
        _make_manifest_record("q1", "digital_pdf", po_number="PO-1"),
        _make_manifest_record("q2", "email_txt", po_number="PO-2"),
    ]
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in manifest_records) + "\n", encoding="utf-8"
    )

    export_payload = {
        "exported_at_utc": "2026-12-26T00:00:00Z",
        "participants": [
            {"participant_id": "P_good1", "quote_order": ["q1", "q2"], "consent_given": 1},
            {
                "participant_id": "P_good2",
                "quote_order_json": json.dumps(["q2", "q1"]),
                "consent_given": 1,
            },
            {"participant_id": "P_fast", "quote_order": ["q1", "q2"], "consent_given": 1},
            {"participant_id": "P_partial", "quote_order": ["q1", "q2"], "consent_given": 1},
        ],
        "submissions": [
            _make_remote_sub("P_good1", "q1", active_s=40.0, typed_chars=2, pasted_chars=1),
            _make_remote_sub("P_good1", "q2", active_s=60.0, typed_chars=6, pasted_chars=1),
            _make_remote_sub("P_good2", "q1", active_s=30.0, use_json_aliases=True),
            _make_remote_sub(
                "P_good2",
                "q2",
                active_s=30.0,
                cost_price="12.00",
                amount="24.00",
                use_json_aliases=True,
            ),
            _make_remote_sub("P_fast", "q1", active_s=2.0),
            _make_remote_sub("P_fast", "q2", active_s=20.0),
            _make_remote_sub("P_partial", "q1", active_s=25.0),
        ],
    }
    export_path = tmp_path / "export.json"
    export_path.write_text(json.dumps(export_payload), encoding="utf-8")

    summary = pull_and_score(
        manifest_path=manifest_path,
        export_json=export_path,
        output_dir=tmp_path / "cohort_default",
        hourly_wage_usd=30.0,
        min_active_time_s=5.0,
        expected_quotes=2,
        include_junk=False,
    )

    assert (tmp_path / "cohort_default" / "cohort_summary.json").is_file()
    assert summary["total_participants"] == 4
    assert summary["junk_participants"] == 2
    assert summary["included_participants"] == 2
    assert summary["participants"]["P_fast"]["is_junk"] is True
    assert summary["participants"]["P_fast"]["junk_reasons"] == ["low_active_time"]
    assert summary["participants"]["P_partial"]["is_junk"] is True
    assert summary["participants"]["P_partial"]["junk_reasons"] == ["incomplete"]

    # P_good1 mean active = 50s, P_good2 mean active = 30s -> mean=40, median=40, q1=35, q3=45
    mean_active = summary["telemetry"]["timing"]["mean_active_time_s"]
    assert mean_active["n"] == 2
    assert mean_active["mean"] == 40.0
    assert mean_active["median"] == 40.0
    assert mean_active["q1"] == 35.0
    assert mean_active["q3"] == 45.0
    assert mean_active["iqr"] == 10.0
    assert mean_active["sd"] == pytest.approx(14.1421, abs=1e-4)

    inter = summary["telemetry"]["interaction"]
    assert inter["pasted_char_ratio"]["mean"] + inter["typed_char_ratio"]["mean"] == pytest.approx(
        1.0, abs=1e-4
    )
    assert summary["telemetry"]["per_field_stats"]["Amount"]["dwell_share"]["n"] == 2
    assert (
        summary["telemetry"]["labor_economics"]["estimated_cost_per_quote_usd"]["n"] == 2
    )
    assert summary["evaluation"]["fields"]["Manufacturer Part Number"]["f1"]["mean"] == 1.0

    iaa = summary["inter_annotator_agreement"]
    assert iaa["pair_count"] == 2
    assert iaa["quotes_compared"] == 2
    assert iaa["mean_mpn_agreement"] == 1.0
    assert iaa["mean_qty_agreement"] == 1.0
    assert iaa["mean_amount_agreement"] == 0.5
    assert iaa["mean_all_three_agreement"] == 0.5

    included_all = pull_and_score(
        manifest_path=manifest_path,
        export_json=export_path,
        output_dir=tmp_path / "cohort_with_junk",
        hourly_wage_usd=30.0,
        min_active_time_s=5.0,
        expected_quotes=2,
        include_junk=True,
    )
    assert included_all["included_participants"] == 4


def test_pull_and_score_non_finite_and_empty_included_cohort(tmp_path: Path) -> None:
    manifest_records = [_make_manifest_record("q1", "digital_pdf", po_number="PO-1")]
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(manifest_records[0]) + "\n", encoding="utf-8")

    export_payload = {
        "participants": [{"participant_id": "P_junk", "quote_order": ["q1"], "consent_given": 1}],
        "submissions": [
            _make_remote_sub(
                "P_junk",
                "q1",
                active_s=1.0,
                qty="inf",
                cost_price="10.50",
                amount="-inf",
                shipping="nan",
            )
        ],
    }
    export_path = tmp_path / "export_nf.json"
    export_path.write_text(json.dumps(export_payload), encoding="utf-8")

    empty_summary = pull_and_score(
        manifest_path=manifest_path,
        export_json=export_path,
        output_dir=tmp_path / "cohort_empty",
        expected_quotes=1,
        min_active_time_s=5.0,
        include_junk=False,
    )
    assert empty_summary["included_participants"] == 0
    assert empty_summary["evaluation"]["pr_hallucination_rate"]["n"] == 0
    assert empty_summary["evaluation"]["pr_hallucination_rate"]["mean"] is None
    assert empty_summary["telemetry"]["timing"]["mean_active_time_s"]["n"] == 0
    assert empty_summary["inter_annotator_agreement"]["pair_count"] == 0

    junk_included = pull_and_score(
        manifest_path=manifest_path,
        export_json=export_path,
        output_dir=tmp_path / "cohort_nf_junk",
        expected_quotes=1,
        min_active_time_s=5.0,
        include_junk=True,
    )
    assert junk_included["included_participants"] == 1
    assert junk_included["evaluation"]["hybrid_ablation"]["raw_schema_pass_rate"]["mean"] == 0.0


def test_compute_inter_annotator_agreement_handles_none_hybrid_rows() -> None:
    manifest_by_id = {"q1": _make_manifest_record("q1", "digital_pdf", po_number="PO-1")}
    valid_pred = build_prediction_record(
        quote_id="q1",
        po_number="PO-1",
        shipping_cost="15.00",
        items=[
            {
                "Line Item": "1",
                "Manufacturer Part Number": "MPN-100",
                "Item Description": "Steel Bracket",
                "Qty": "2",
                "Cost Price": "10.50",
                "Amount": "21.00",
            }
        ],
        active_time_s=10.0,
        wall_time_s=10.0,
        participant_id="P1",
    )
    bad_pred_a = build_prediction_record(
        quote_id="q1",
        po_number="PO-1",
        shipping_cost="0",
        items=[{"Line Item": "1", "Qty": "nonfinite:inf"}],
        active_time_s=10.0,
        wall_time_s=10.0,
        participant_id="P2",
    )
    bad_pred_b = build_prediction_record(
        quote_id="q1",
        po_number="PO-1",
        shipping_cost="0",
        items=[],
        active_time_s=10.0,
        wall_time_s=10.0,
        participant_id="P3",
    )

    iaa_mixed = compute_inter_annotator_agreement(
        {"P1": [valid_pred], "P2": [bad_pred_a], "P3": [bad_pred_b]},
        manifest_by_id,
    )
    assert iaa_mixed["pair_count"] == 3
    assert iaa_mixed["mean_mpn_agreement"] == 0.0
    assert iaa_mixed["mean_all_three_agreement"] == 0.0


@pytest.mark.parametrize(
    "payload",
    [
        "<svg><style><img src=x onerror=alert(1)></style></svg><div>Quote</div>",
        "<svg><style><script>alert(1)</script></style></svg><div>Quote</div>",
        "<math><style><script>alert(1)</script></style></math><div>Quote</div>",
    ],
)
def test_preview_sanitizes_svg_and_math_style_mxss(tmp_path: Path, payload: str) -> None:
    target = tmp_path / "mxss_quote.html"
    target.write_text(payload, encoding="utf-8")

    ctype, body = render_quote_preview(target)
    rendered = body.decode("utf-8")
    lowered = rendered.lower()

    assert ctype == "text/html; charset=utf-8"
    assert "<script" not in lowered
    assert "onerror" not in lowered
    assert "Quote" in rendered
