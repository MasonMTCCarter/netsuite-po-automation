"""Streamlit entrypoint for the NetSuite PO Import Generator."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from netsuite_po.config import (  # noqa: E402
    AppSettings,
    SecretsSyntaxError,
    load_settings,
    require_authentication,
)
from netsuite_po.gemini_client import (  # noqa: E402
    DEFAULT_MODEL_CHAIN,
    GeminiClient,
    GeminiFallbackExhaustedError,
    build_extraction_prompt,
)
from netsuite_po.parsers import (  # noqa: E402
    FileParseError,
    ParsedInput,
    parse_text_input,
    parse_uploaded_file,
)
from netsuite_po.rate_limit import DailyRateLimiter, check_and_consume_quota  # noqa: E402
from netsuite_po.sample_data import (  # noqa: E402
    SAMPLE_CACHE_MODEL_ID,
    match_sample_order_cache,
)
from netsuite_po.schemas import AuditEntry  # noqa: E402
from netsuite_po.storage import load_project_mappings_with_status, sync_export_history_to_github  # noqa: E402
from netsuite_po.transforms import process_order_dataframe  # noqa: E402
from netsuite_po.ui import (  # noqa: E402
    Step3Context,
    render_config_expander,
    render_demo_banner,
    render_footer,
    render_progress_stepper,
    render_session_export_history,
    render_step1_po_details,
    render_step2_order_input,
    render_step3_results,
    render_theme_and_header,
)

MAPPINGS_FILE = ROOT_DIR / "project_mappings.json"
EXAMPLE_MAPPINGS_FILE = ROOT_DIR / "project_mappings.example.json"
SPLIT_RULES_FILE = ROOT_DIR / "split_rules.json"
EXAMPLE_SPLIT_RULES_FILE = ROOT_DIR / "split_rules.example.json"
LOGO_FILE = ROOT_DIR / "logo.png"


@dataclass(frozen=True)
class ProcessOrderRequest:
    """Bundled inputs for executing the order extraction and audit pipeline."""

    input_type: str
    uploaded_file_obj: Any
    text_input: str
    po_number: str
    expected_date: date | None
    custom_instructions: str


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str) -> GeminiClient:
    """Reuse a single GeminiClient instance across Streamlit reruns."""
    return GeminiClient(api_key=api_key)


@st.cache_resource(show_spinner=False)
def get_daily_rate_limiter() -> DailyRateLimiter:
    """Share a single thread-safe daily rate limiter across public demo sessions."""
    return DailyRateLimiter()


def clear_results() -> None:
    """Reset processed order state when order inputs change."""
    st.session_state.processed_df = None
    st.session_state.shipping_cost = None
    st.session_state.raw_ai_output = None
    st.session_state.indivisible_warnings = False
    st.session_state.fallback_notes = []
    st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1


def init_session_state(settings: AppSettings) -> None:
    """Initialize session state once per session (load project_mappings once, not every rerun)."""
    defaults = {
        "processed_df": None,
        "shipping_cost": None,
        "raw_ai_output": None,
        "indivisible_warnings": False,
        "fallback_notes": [],
        "mapping_version": 0,
        "editor_version": 0,
        "audit_history": [],
        "mappings_load_warning": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state.pop("_reset_order_inputs", False):
        st.session_state["po_number_input"] = ""
        st.session_state["expected_date_input"] = None
        st.session_state["order_text_input"] = ""

    if "project_mappings" not in st.session_state:
        mappings, load_warning = load_project_mappings_with_status(
            local_path=MAPPINGS_FILE,
            config=settings.github_config,
            fallback_path=EXAMPLE_MAPPINGS_FILE,
        )
        st.session_state.project_mappings = mappings
        st.session_state.mappings_load_warning = load_warning


def _parse_order_source(request: ProcessOrderRequest) -> ParsedInput | None:
    if request.input_type == "📁 Upload File (PDF, Image, Excel, CSV)":
        if not request.uploaded_file_obj:
            st.warning("⚠️ Please upload a file in Step 2.")
            return None
        return parse_uploaded_file(
            request.uploaded_file_obj.name,
            request.uploaded_file_obj.getvalue(),
        )
    return parse_text_input(request.text_input)


def _record_and_sync_audit(
    audit_entry: dict[str, Any],
    settings: AppSettings,
) -> None:
    st.session_state.audit_history.insert(0, audit_entry)
    github_cfg = settings.github_config
    if github_cfg is None:
        return
    with st.spinner("Syncing to GitHub Audit Log..."):
        ok, err = sync_export_history_to_github(audit_entry, config=github_cfg)
        if not ok:
            if err:
                st.error(err)
            st.toast("Saved locally, but failed to sync audit log to GitHub.", icon="⚠️")


def _execute_order_extraction(
    request: ProcessOrderRequest,
    gemini_client: GeminiClient,
    settings: AppSettings,
    stepper_slot: Any,
    banner_slot: Any,
    daily_limiter: DailyRateLimiter,
) -> None:
    parsed_input = _parse_order_source(request)
    if parsed_input is None:
        return

    cached_sample = (
        match_sample_order_cache(
            parsed_input.text_content,
            custom_instructions=request.custom_instructions,
            po_number=request.po_number,
        )
        if parsed_input.file_bytes is None
        else None
    )
    if cached_sample is not None:
        order_output, model_used, raw_output = cached_sample
        st.session_state.fallback_notes = []
    else:
        allowed, limit_msg = check_and_consume_quota(
            st.session_state,
            daily_limiter,
            action="extract",
        )
        if not allowed:
            st.warning(f"⏳ {limit_msg}")
            return

        prompt = build_extraction_prompt(
            po_number=request.po_number,
            custom_instructions=request.custom_instructions,
            company_name=settings.company_name,
        )
        with st.spinner(
            "⏳ Extracting line items and applying PR/WBS rules (typically 10–25 seconds)..."
        ):
            order_output, model_used, raw_output = gemini_client.extract_order(
                prompt,
                text_content=parsed_input.text_content,
                file_bytes=parsed_input.file_bytes,
                mime_type=parsed_input.mime_type,
            )
        st.session_state.fallback_notes = list(gemini_client.last_fallback_notes)

    st.session_state.raw_ai_output = raw_output
    raw_df = pd.DataFrame([item.model_dump(by_alias=True) for item in order_output.items])
    if raw_df.empty:
        st.warning("⚠️ No valid order items could be found in this document.")

    expected_date_str = (
        request.expected_date.strftime("%m/%d/%Y") if request.expected_date else None
    )
    processed_df, has_indivisible = process_order_dataframe(
        raw_df,
        mappings=st.session_state.project_mappings,
        combo_rules=settings.split_rules,
        expected_date=expected_date_str,
    )
    st.session_state.processed_df = processed_df
    st.session_state.shipping_cost = order_output.shipping_cost
    st.session_state.indivisible_warnings = has_indivisible
    st.session_state.editor_version += 1

    total_order_val = (
        float((processed_df["Qty"] * processed_df["Cost Price"]).sum())
        if not processed_df.empty
        else 0.0
    )
    audit_entry = AuditEntry(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        po_number=request.po_number.strip() or "None",
        source=parsed_input.source_name,
        line_items=len(processed_df),
        order_total=round(total_order_val, 2),
        shipping=round(float(order_output.shipping_cost), 2)
        if order_output.shipping_cost is not None
        else 0.0,
        model_used=model_used,
    ).model_dump(by_alias=True)
    _record_and_sync_audit(audit_entry, settings)

    with stepper_slot:
        render_progress_stepper(has_order_input=True, has_results=True)
    banner_slot.empty()

    if model_used == SAMPLE_CACHE_MODEL_ID:
        st.toast("Sample order processed from cache (0 AI tokens used).", icon="⚡")
    else:
        st.toast("Order successfully processed!", icon="✅")
        if model_used != DEFAULT_MODEL_CHAIN[0]:
            st.toast(f"Notice: A backup AI model ({model_used}) was used.", icon="⚠️")


def _handle_process_order(
    request: ProcessOrderRequest,
    gemini_client: GeminiClient,
    settings: AppSettings,
    stepper_slot: Any,
    banner_slot: Any,
    daily_limiter: DailyRateLimiter,
) -> None:
    clear_results()
    try:
        _execute_order_extraction(
            request,
            gemini_client,
            settings,
            stepper_slot,
            banner_slot,
            daily_limiter,
        )
    except FileParseError as exc:
        st.error(f"⚠️ {exc}")
    except ValidationError as exc:
        st.error("⚠️ The AI returned improperly formatted data. Please click Process again.")
        with st.expander("Show Validation Error Details"):
            st.error(str(exc))
    except json.JSONDecodeError:
        st.error(
            "⚠️ The system had trouble formatting the output. Please click 'Process Order' again."
        )
    except GeminiFallbackExhaustedError:
        st.error("⏳ Server busy across all fallback models. Please wait 1 minute and try again.")
    except Exception as exc:
        st.error(f"⚠️ Error: {exc}")


def main() -> None:
    """Run the Streamlit application entrypoint."""
    st.set_page_config(
        page_title="NetSuite PO Import Generator",
        layout="wide",
        page_icon="📋",
    )

    try:
        settings = load_settings(
            split_rules_path=SPLIT_RULES_FILE,
            split_rules_fallback_path=EXAMPLE_SPLIT_RULES_FILE,
        )
    except SecretsSyntaxError as exc:
        st.error(f"⚠️ Configuration Error: {exc}")
        st.stop()

    # Gate access BEFORE loading API keys, mappings, or UI.
    require_authentication(settings.app_password, logo_path=LOGO_FILE)

    init_session_state(settings)
    render_theme_and_header(LOGO_FILE)
    banner_slot = st.empty()
    with banner_slot:
        render_demo_banner()

    if st.session_state.get("mappings_load_warning"):
        st.warning(f"⚠️ {st.session_state.mappings_load_warning}")

    if not settings.gemini_api_key:
        st.error(
            "⚠️ System Configuration Missing: GEMINI_API_KEY was not found in Streamlit Secrets."
        )
        st.stop()

    gemini_client = get_gemini_client(settings.gemini_api_key)
    daily_limiter = get_daily_rate_limiter()
    custom_instructions = render_config_expander(settings, MAPPINGS_FILE, clear_results)
    stepper_slot = st.empty()
    has_results = st.session_state.processed_df is not None
    if has_results:
        with st.expander("Steps 1 & 2 · PO Details & Order Source (Edit / Re-run)", expanded=False):
            po_number, expected_date = render_step1_po_details()
            input_type, uploaded_file_obj, text_input = render_step2_order_input(clear_results)
            col_process, col_debug = st.columns([3, 1])
            with col_process:
                process_clicked = st.button(
                    "Process Order & Generate CSV", type="primary", width="stretch"
                )
            with col_debug:
                debug_mode = st.toggle("Debug Mode", help="Show raw JSON output from the AI")
    else:
        po_number, expected_date = render_step1_po_details()
        input_type, uploaded_file_obj, text_input = render_step2_order_input(clear_results)
        st.write("")
        col_process, col_debug = st.columns([3, 1])
        with col_process:
            process_clicked = st.button(
                "Process Order & Generate CSV", type="primary", width="stretch"
            )
        with col_debug:
            debug_mode = st.toggle("Debug Mode", help="Show raw JSON output from the AI")

    has_order_input = bool(uploaded_file_obj) or bool(text_input.strip())
    with stepper_slot:
        render_progress_stepper(
            has_order_input=has_order_input,
            has_results=st.session_state.processed_df is not None,
        )

    if process_clicked:
        _handle_process_order(
            ProcessOrderRequest(
                input_type=input_type,
                uploaded_file_obj=uploaded_file_obj,
                text_input=text_input,
                po_number=po_number,
                expected_date=expected_date,
                custom_instructions=custom_instructions,
            ),
            gemini_client,
            settings,
            stepper_slot,
            banner_slot,
            daily_limiter,
        )
        if st.session_state.processed_df is not None:
            st.rerun()

    expected_date_str = expected_date.strftime("%m/%d/%Y") if expected_date else None
    render_step3_results(
        Step3Context(
            gemini_client=gemini_client,
            po_number=po_number,
            expected_date=expected_date_str,
            settings=settings,
            mappings_path=MAPPINGS_FILE,
            debug_mode=debug_mode,
            on_clear=clear_results,
            daily_limiter=daily_limiter,
        )
    )
    render_session_export_history()
    render_footer()


main()
