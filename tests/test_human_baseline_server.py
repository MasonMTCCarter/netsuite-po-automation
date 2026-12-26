"""Unit tests for the local human baseline HTTP server and session state."""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
from typing import Any

import pytest

from benchmarks.human_baseline.server import (
    BaselineHTTPServer,
    SessionState,
    load_or_init_session,
)
from tests._human_baseline_fixtures import init_single_quote_session, make_manifest_record


def _build_clean_submission_payload() -> dict[str, Any]:
    return {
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


def _build_typo_submission_payload() -> dict[str, Any]:
    return {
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


def _setup_two_quote_session(tmp_path: Path) -> tuple[Path, Path, SessionState]:
    quotes_dir = tmp_path / "quotes"
    quotes_dir.mkdir()
    records = [
        make_manifest_record("q_clean", "digital_pdf", po_number="PO-1001"),
        make_manifest_record("q_typo", "email_txt", po_number="PO-1002"),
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
    return manifest_path, out_dir, state


def _assert_session_summary(summary: dict[str, Any], out_dir: Path) -> None:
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
    assert tel_overall["per_field_stats"]["Manufacturer Part Number"]["pasted_char_ratio"] == round(
        20 / 30, 4
    )
    assert tel_overall["labor_economics"]["estimated_cost_per_quote_usd"] == 0.5
    assert (out_dir / "h1_eval_report.json").exists()
    assert (out_dir / "h1_summary.json").exists()


def test_session_submission_checkpoint_resume_and_evaluate_scoring(tmp_path: Path) -> None:
    manifest_path, out_dir, state = _setup_two_quote_session(tmp_path)

    status1 = state.record_submission(_build_clean_submission_payload())
    assert status1["completed"] == 1
    assert status1["current_quote"]["quote_id"] == "q_typo"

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

    # Arithmetic typo (Amount=25.00 instead of 21.00) fails raw, succeeds post-hybrid.
    status2 = resumed.record_submission(_build_typo_submission_payload())
    assert status2["done"] is True
    _assert_session_summary(resumed.compute_score(), out_dir)


@pytest.mark.parametrize(("typed", "pasted"), [(2, 1), (6, 1), (1, 2), (5, 2), (0, 0)])
def test_pasted_and_typed_ratios_sum_to_one(tmp_path: Path, typed: int, pasted: int) -> None:
    state = init_single_quote_session(tmp_path, "q_ratio", "Ratio test", f"run_{typed}_{pasted}")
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
        assert field_stats["pasted_char_ratio"] + field_stats["typed_char_ratio"] == pytest.approx(
            1.0
        )
        return

    assert tel_line["pasted_char_ratio"] == 0.0
    assert tel_line["typed_char_ratio"] == 0.0
    assert inter["pasted_char_ratio"] == 0.0
    assert inter["typed_char_ratio"] == 0.0


def test_server_resolve_quote_file_blocks_path_traversal(tmp_path: Path) -> None:
    (tmp_path / "secret_outside.txt").write_text("do not read", encoding="utf-8")
    data_dir = tmp_path / "data"
    (data_dir / "quotes").mkdir(parents=True)
    (data_dir / "quotes" / "q_ok.txt").write_text("ok quote", encoding="utf-8")

    rec_ok = make_manifest_record("q_ok", "email_txt")
    rec_escape = make_manifest_record("q_escape", "email_txt")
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
    state = init_single_quote_session(tmp_path, "q_http", "HTTP test", "run_http")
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
    state = init_single_quote_session(tmp_path, "q_nf", "Non-finite test", "run_nf")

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
