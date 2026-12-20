"""Thin Streamlit Community Cloud entrypoint for NetSuite PO Import Generator v2."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from netsuite_po.config import SecretsSyntaxError, load_settings, require_authentication  # noqa: E402
from netsuite_po.gemini_client import (  # noqa: E402
    DEFAULT_MODEL_CHAIN,
    GeminiClient,
    GeminiFallbackExhaustedError,
    build_extraction_prompt,
)
from netsuite_po.parsers import FileParseError, parse_text_input, parse_uploaded_file  # noqa: E402
from netsuite_po.schemas import AuditEntry  # noqa: E402
from netsuite_po.storage import load_pr_mappings_with_status, sync_audit_log_to_github  # noqa: E402
from netsuite_po.transforms import process_order_dataframe  # noqa: E402
from netsuite_po.ui import (  # noqa: E402
    render_config_expander,
    render_progress_stepper,
    render_session_audit_log,
    render_step1_po_details,
    render_step2_order_input,
    render_step3_results,
    render_theme_and_header,
)

MAPPINGS_FILE = ROOT_DIR / "pr_mappings.json"
COMBO_SPLITS_FILE = ROOT_DIR / "combo_splits.json"
LOGO_FILE = ROOT_DIR / "logo.png"

st.set_page_config(
    page_title="NetSuite PO Import Generator",
    layout="wide",
    page_icon="📋",
)

try:
    settings = load_settings(combo_splits_path=COMBO_SPLITS_FILE)
except SecretsSyntaxError as exc:
    st.error(f"⚠️ Configuration Error: {exc}")
    st.stop()

# Gate access BEFORE loading API keys, mappings, or UI.
require_authentication(settings.app_password, logo_path=LOGO_FILE)


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str) -> GeminiClient:
    """Reuse a single GeminiClient instance across Streamlit reruns."""
    return GeminiClient(api_key=api_key)


def clear_results() -> None:
    """Reset processed order state when order inputs change."""
    st.session_state.processed_df = None
    st.session_state.shipping_cost = None
    st.session_state.raw_ai_output = None
    st.session_state.indivisible_warnings = False
    st.session_state.fallback_notes = []
    st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1


def init_session_state() -> None:
    """Initialize session state once per session (load pr_mappings once, not every rerun)."""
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

    if "pr_mappings" not in st.session_state:
        mappings, load_warning = load_pr_mappings_with_status(
            local_path=MAPPINGS_FILE,
            repo=settings.effective_data_repo,
            branch=settings.effective_data_branch,
            token=settings.github_token,
        )
        st.session_state.pr_mappings = mappings
        st.session_state.mappings_load_warning = load_warning


init_session_state()
theme_key = render_theme_and_header(LOGO_FILE)

if st.session_state.get("mappings_load_warning"):
    st.warning(f"⚠️ {st.session_state.mappings_load_warning}")

if not settings.gemini_api_key:
    st.error("⚠️ System Configuration Missing: GEMINI_API_KEY was not found in Streamlit Secrets.")
    st.stop()

gemini_client = get_gemini_client(settings.gemini_api_key)

custom_instructions = render_config_expander(settings, MAPPINGS_FILE, clear_results)
stepper_slot = st.empty()
po_number, expected_date = render_step1_po_details()
input_type, uploaded_file_obj, text_input = render_step2_order_input(clear_results)

has_order_input = bool(uploaded_file_obj) or bool(text_input.strip())
with stepper_slot:
    render_progress_stepper(
        has_order_input=has_order_input,
        has_results=st.session_state.processed_df is not None,
    )

st.write("")
process_label = (
    "🎄 Process Order & Generate CSV"
    if theme_key == "holiday"
    else "🚀 Process Order & Generate CSV"
)
col_process, col_debug = st.columns([3, 1])
with col_process:
    process_clicked = st.button(process_label, type="primary", width="stretch")
with col_debug:
    debug_mode = st.toggle("🐞 Debug Mode", help="Show raw JSON output from the AI")

if process_clicked:
    clear_results()
    try:
        if input_type == "📁 Upload File (PDF, Image, Excel, CSV)":
            if not uploaded_file_obj:
                st.warning("⚠️ Please upload a file in Step 2.")
                st.stop()
            parsed_input = parse_uploaded_file(
                uploaded_file_obj.name,
                uploaded_file_obj.getvalue(),
            )
        else:
            parsed_input = parse_text_input(text_input)

        prompt = build_extraction_prompt(
            po_number=po_number,
            custom_instructions=custom_instructions,
            company_name=settings.company_name,
        )

        with st.spinner(
            "⏳ Analyzing order details... This usually takes 30 seconds to 2 minutes."
        ):
            order_output, model_used, raw_output = gemini_client.extract_order(
                prompt,
                text_content=parsed_input.text_content,
                file_bytes=parsed_input.file_bytes,
                mime_type=parsed_input.mime_type,
            )

        st.session_state.raw_ai_output = raw_output
        st.session_state.fallback_notes = list(gemini_client.last_fallback_notes)
        items_data = [item.model_dump(by_alias=True) for item in order_output.items]
        raw_df = pd.DataFrame(items_data)
        if raw_df.empty:
            st.warning("⚠️ No valid order items could be found in this document.")

        expected_date_str = expected_date.strftime("%m/%d/%Y") if expected_date else None
        processed_df, has_indivisible = process_order_dataframe(
            raw_df,
            mappings=st.session_state.pr_mappings,
            combo_rules=settings.combo_splits,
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
            po_number=po_number.strip() or "None",
            source=parsed_input.source_name,
            line_items=len(processed_df),
            order_total=round(total_order_val, 2),
            shipping=round(float(order_output.shipping_cost), 2)
            if order_output.shipping_cost is not None
            else 0.0,
            model_used=model_used,
        ).model_dump(by_alias=True)

        st.session_state.audit_history.insert(0, audit_entry)

        if settings.github_token and settings.effective_data_repo:
            with st.spinner("Syncing to GitHub Audit Log..."):
                ok, err = sync_audit_log_to_github(
                    audit_entry,
                    repo=settings.effective_data_repo,
                    branch=settings.effective_data_branch,
                    token=settings.github_token,
                )
                if not ok:
                    if err:
                        st.error(err)
                    st.toast("Saved locally, but failed to sync audit log to GitHub.", icon="⚠️")

        with stepper_slot:
            render_progress_stepper(has_order_input=True, has_results=True)

        st.toast("Order successfully processed!", icon="✅")
        if model_used != DEFAULT_MODEL_CHAIN[0]:
            st.toast(f"Notice: A backup AI model ({model_used}) was used.", icon="⚠️")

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

expected_date_str = expected_date.strftime("%m/%d/%Y") if expected_date else None
render_step3_results(
    gemini_client=gemini_client,
    po_number=po_number,
    expected_date=expected_date_str,
    settings=settings,
    mappings_path=MAPPINGS_FILE,
    debug_mode=debug_mode,
    on_clear=clear_results,
    theme_key=theme_key,
)
render_session_audit_log()
