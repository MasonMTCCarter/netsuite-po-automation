"""Local HTTP server and CLI for the timed, blinded H1 human manual baseline."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import webbrowser
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from benchmarks.human_baseline.preview import render_quote_preview
from benchmarks.human_baseline.subset import (
    PredictionInput,
    append_jsonl,
    blind_quote_metadata,
    build_prediction_record,
    load_completed_ids,
    load_jsonl,
    neutralize_non_finite,
    order_subset_for_participant,
    score_session,
    select_stratified_subset,
)

_UI_HTML_PATH = Path(__file__).with_name("ui.html")
_BIND_HOST = "127.0.0.1"
_MAX_BODY_BYTES = 2 * 1024 * 1024
_NUMERIC_ITEM_COLS = frozenset({"Qty", "Cost Price", "Amount", "Confidence Score"})


class _PayloadTooLargeError(ValueError):
    """Raised when an HTTP JSON request body exceeds _MAX_BODY_BYTES."""


def _parse_finite_nonneg(value: Any, name: str, *, default: float | None = None) -> float:
    if value is None and default is not None:
        return default
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite non-negative number.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number.") from exc
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return num


def _validate_submission_payload(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], float, float, float]:
    items = [] if "items" not in payload else payload["items"]
    if not isinstance(items, list) or not all(isinstance(r, dict) for r in items):
        raise ValueError("items must be a list of objects.")

    telemetry_in = {} if "telemetry" not in payload else payload["telemetry"]
    if not isinstance(telemetry_in, dict):
        raise ValueError("telemetry must be an object.")

    active_time_s = _parse_finite_nonneg(
        telemetry_in.get("active_time_s"), "active_time_s", default=0.0
    )
    wall_time_s = _parse_finite_nonneg(
        telemetry_in.get("wall_time_s"), "wall_time_s", default=active_time_s
    )
    paused_time_s = _parse_finite_nonneg(
        telemetry_in.get("paused_time_s"), "paused_time_s", default=0.0
    )
    sanitized_items = [
        {k: (neutralize_non_finite(v) if k in _NUMERIC_ITEM_COLS else v) for k, v in row.items()}
        for row in items
    ]
    return sanitized_items, telemetry_in, active_time_s, wall_time_s, paused_time_s


@dataclass
class SessionState:
    """In-memory and on-disk state for a single H1 human baseline session."""

    manifest_path: Path
    output_dir: Path
    participant_id: str
    hourly_wage_usd: float
    subset: list[dict[str, Any]]
    completed_ids: set[str] = field(default_factory=set)

    @property
    def predictions_path(self) -> Path:
        return self.output_dir / "h1_predictions.jsonl"

    @property
    def telemetry_path(self) -> Path:
        return self.output_dir / "h1_telemetry.jsonl"

    @property
    def subset_ids(self) -> list[str]:
        return [str(rec["quote_id"]) for rec in self.subset]

    def get_manifest_record(self, quote_id: str) -> dict[str, Any] | None:
        for rec in self.subset:
            if str(rec["quote_id"]) == quote_id:
                return rec
        return None

    def resolve_quote_file(self, quote_id: str) -> Path | None:
        rec = self.get_manifest_record(quote_id)
        if rec is None:
            return None
        root_dir = self.manifest_path.parent.resolve()
        file_path = (root_dir / str(rec["file_path"])).resolve()
        if not file_path.is_relative_to(root_dir):
            return None
        return file_path if file_path.exists() else None

    def next_pending(self) -> tuple[int, dict[str, Any]] | None:
        for idx, rec in enumerate(self.subset, start=1):
            if str(rec["quote_id"]) not in self.completed_ids:
                return idx, rec
        return None

    def status_payload(self) -> dict[str, Any]:
        pending = self.next_pending()
        current_quote = (
            blind_quote_metadata(pending[1], index=pending[0], total=len(self.subset))
            if pending is not None
            else None
        )
        return {
            "participant_id": self.participant_id,
            "total": len(self.subset),
            "completed": len(self.completed_ids),
            "done": pending is None,
            "current_quote": current_quote,
            "output_dir": str(self.output_dir),
        }

    def record_submission(self, payload: dict[str, Any]) -> dict[str, Any]:
        quote_id = str(payload.get("quote_id", "")).strip()
        rec = self.get_manifest_record(quote_id)
        if rec is None:
            raise ValueError(f"Unknown quote_id: {quote_id}")
        if quote_id in self.completed_ids:
            raise ValueError(f"Quote already submitted: {quote_id}")

        items, telemetry_in, active_time_s, wall_time_s, paused_time_s = _validate_submission_payload(
            payload
        )
        shipping_cost = neutralize_non_finite(payload.get("shipping_cost"))

        pred_rec = build_prediction_record(
            PredictionInput(
                quote_id=quote_id,
                po_number=str(rec.get("po_number", "")),
                shipping_cost=shipping_cost,
                items=items,
                active_time_s=active_time_s,
                wall_time_s=wall_time_s,
                participant_id=self.participant_id,
            )
        )
        typed_chars = int(telemetry_in.get("typed_chars", 0))
        pasted_chars = int(telemetry_in.get("pasted_chars", 0))
        total_chars = typed_chars + pasted_chars
        pasted_ratio = round(pasted_chars / total_chars, 4) if total_chars > 0 else 0.0
        typed_ratio = round(1.0 - pasted_ratio, 4) if total_chars > 0 else 0.0

        telemetry_rec = {
            "quote_id": quote_id,
            "participant_id": self.participant_id,
            "archetype": str(rec.get("archetype", "unknown")),
            "split": str(rec.get("split", "")),
            "submitted_at_utc": datetime.now(UTC).isoformat(),
            "submitted_item_count": len(items),
            "wall_time_s": round(wall_time_s, 4),
            "active_time_s": round(active_time_s, 4),
            "paused_time_s": round(paused_time_s, 4),
            "pause_count": int(telemetry_in.get("pause_count", 0)),
            "time_to_first_input_s": telemetry_in.get("time_to_first_input_s"),
            "keystrokes": int(telemetry_in.get("keystrokes", 0)),
            "backspaces": int(telemetry_in.get("backspaces", 0)),
            "typed_chars": typed_chars,
            "pasted_chars": pasted_chars,
            "pasted_char_ratio": pasted_ratio,
            "typed_char_ratio": typed_ratio,
            "paste_events": int(telemetry_in.get("paste_events", 0)),
            "row_adds": int(telemetry_in.get("row_adds", 0)),
            "row_deletes": int(telemetry_in.get("row_deletes", 0)),
            "focus_blur_count": int(telemetry_in.get("focus_blur_count", 0)),
            "external_open_count": int(telemetry_in.get("external_open_count", 0)),
            "used_auto_calc": bool(telemetry_in.get("used_auto_calc", False)),
            "per_field_edit_counts": telemetry_in.get("per_field_edit_counts") or {},
            "per_field_stats": telemetry_in.get("per_field_stats") or {},
            "difficulty_1_to_5": telemetry_in.get("difficulty_1_to_5"),
            "notes": str(telemetry_in.get("notes", "")).strip(),
        }

        append_jsonl(self.predictions_path, pred_rec)
        append_jsonl(self.telemetry_path, telemetry_rec)
        self.completed_ids.add(quote_id)
        return self.status_payload()

    def compute_score(self) -> dict[str, Any]:
        return score_session(
            manifest_path=self.manifest_path,
            subset_ids=self.subset_ids,
            predictions_path=self.predictions_path,
            telemetry_path=self.telemetry_path,
            output_dir=self.output_dir,
            hourly_wage_usd=self.hourly_wage_usd,
        )


def load_or_init_session(
    *,
    manifest_path: Path,
    output_dir: Path,
    participant_id: str,
    n_per_archetype: int,
    seed: int,
    hourly_wage_usd: float,
    quote_ids: list[str] | None = None,
) -> SessionState:
    """Initialize a new H1 session or resume an existing one from session_config.json."""
    manifest_records = load_jsonl(manifest_path)
    if not manifest_records:
        raise ValueError(f"Manifest is empty or missing: {manifest_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "session_config.json"

    if config_path.exists() and not quote_ids:
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        saved_ids = saved.get("subset_ids") or []
        subset = select_stratified_subset(manifest_records, quote_ids=saved_ids)
    else:
        subset = select_stratified_subset(
            manifest_records,
            n_per_archetype=n_per_archetype,
            seed=seed,
            quote_ids=quote_ids,
        )
        if not quote_ids:
            subset = order_subset_for_participant(subset, participant_id=participant_id, seed=seed)
        config_payload = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "manifest_path": str(manifest_path),
            "participant_id": participant_id,
            "n_per_archetype": n_per_archetype,
            "seed": seed,
            "hourly_wage_usd": hourly_wage_usd,
            "subset_ids": [str(r["quote_id"]) for r in subset],
        }
        config_path.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")

    predictions_path = output_dir / "h1_predictions.jsonl"
    completed = load_completed_ids(predictions_path) & {str(r["quote_id"]) for r in subset}
    return SessionState(
        manifest_path=manifest_path,
        output_dir=output_dir,
        participant_id=participant_id,
        hourly_wage_usd=hourly_wage_usd,
        subset=subset,
        completed_ids=completed,
    )


def _open_file_externally(file_path: Path) -> bool:
    cmd = ["open", str(file_path)] if sys.platform == "darwin" else ["xdg-open", str(file_path)]
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


class BaselineHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying H1 SessionState."""

    def __init__(self, server_address: tuple[str, int], state: SessionState) -> None:
        self.state = state
        super().__init__(server_address, BaselineRequestHandler)


class BaselineRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the blinded H1 workstation UI and JSON API."""

    server: BaselineHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: {raw_len!r}") from exc
        if length < 0:
            raise ValueError("Content-Length cannot be negative.")
        if length > _MAX_BODY_BYTES:
            raise _PayloadTooLargeError(f"Request body exceeds {_MAX_BODY_BYTES} bytes limit.")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", _UI_HTML_PATH.read_bytes())
            return
        if path == "/api/session":
            self._send_json(HTTPStatus.OK, self.server.state.status_payload())
            return
        if path == "/api/score":
            self._send_json(HTTPStatus.OK, self.server.state.compute_score())
            return
        if path.startswith("/api/quote/") and path.endswith("/preview"):
            quote_id = unquote(path[len("/api/quote/") : -len("/preview")])
            self._handle_preview(quote_id)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def _handle_preview(self, quote_id: str) -> None:
        file_path = self.server.state.resolve_quote_file(quote_id)
        if file_path is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Quote file not found: {quote_id}"})
            return
        content_type, body = render_quote_preview(file_path)
        self._send_bytes(HTTPStatus.OK, content_type, body)

    def _handle_open_external(self, quote_id: str) -> None:
        file_path = self.server.state.resolve_quote_file(quote_id)
        if file_path is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Quote file not found: {quote_id}"})
            return
        opened = _open_file_externally(file_path)
        self._send_json(HTTPStatus.OK, {"opened": opened, "file_name": file_path.name})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/submit":
            try:
                status_payload = self.server.state.record_submission(self._read_json_body())
            except _PayloadTooLargeError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
                return
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, status_payload)
            return
        if path.startswith("/api/open-external/"):
            quote_id = unquote(path[len("/api/open-external/") :])
            self._handle_open_external(quote_id)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the timed, blinded H1 human manual baseline workstation."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("benchmarks/data/real_world/manifest.jsonl"),
        help="Path to benchmark manifest.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/runs/real_world/human"),
        help="Directory to store h1_predictions.jsonl, h1_telemetry.jsonl, and reports.",
    )
    parser.add_argument(
        "--n-per-archetype",
        type=int,
        default=2,
        help="Number of quotes per archetype (default 2 -> 10 quotes total; 0 = all quotes).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Deterministic seed for stratified subset selection and presentation shuffle.",
    )
    parser.add_argument(
        "--participant",
        type=str,
        default="P1",
        help="Participant identifier recorded in predictions and telemetry.",
    )
    parser.add_argument(
        "--hourly-wage",
        type=float,
        default=28.0,
        help="Assumed procurement buyer hourly wage (USD) for labor economics calculations.",
    )
    parser.add_argument(
        "--quote-ids",
        type=str,
        default="",
        help="Optional comma-separated explicit quote_ids overriding stratified sampling.",
    )
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP server port.")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the workstation URL in the default browser.",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Re-score existing predictions/telemetry in --output-dir without starting server.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    explicit_ids = [qid.strip() for qid in args.quote_ids.split(",") if qid.strip()] or None
    state = load_or_init_session(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        participant_id=args.participant,
        n_per_archetype=args.n_per_archetype,
        seed=args.seed,
        hourly_wage_usd=args.hourly_wage,
        quote_ids=explicit_ids,
    )

    if args.score_only:
        summary = state.compute_score()
        print(json.dumps(summary, indent=2))
        return

    server = BaselineHTTPServer((_BIND_HOST, args.port), state)
    scheme = "http"
    local_url = f"{scheme}://{_BIND_HOST}:{server.server_port}/"
    print(f"H1 Human Baseline Workstation running at {local_url}")
    print(
        f"Manifest: {state.manifest_path} "
        f"({len(state.subset)} quotes selected, {len(state.completed_ids)} completed)"
    )
    print(f"Outputs:  {state.output_dir}")
    print("Press Ctrl+C to stop (progress is saved after every quote).")

    if not args.no_browser:
        webbrowser.open(local_url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped H1 server. Resume anytime with the same --output-dir.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
