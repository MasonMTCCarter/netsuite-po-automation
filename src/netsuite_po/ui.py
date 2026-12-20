"""Streamlit UI rendering helpers for the NetSuite PO Import Generator."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import streamlit as st

from netsuite_po.config import AppSettings
from netsuite_po.gemini_client import GeminiClient, GeminiFallbackExhaustedError
from netsuite_po.storage import save_pr_mappings
from netsuite_po.transforms import (
    apply_order_metadata,
    apply_pr_mappings,
    apply_quick_edit,
    extract_unmapped_pr_values,
    recalculate_amounts,
    sanitize_dataframe,
    sanitize_filename_prefix,
    validate_export_dataframe,
)

ThemeKey = Literal["light", "dark", "holiday"]

THEME_OPTIONS: dict[str, ThemeKey] = {
    "☀️ Light": "light",
    "🌙 Dark": "dark",
    "🎄 Holiday": "holiday",
}

BASE_CSS = """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 4.25rem !important;
        padding-bottom: 3rem !important;
        max-width: 1180px;
    }

    /* Application Header */
    .po-header {
        position: relative;
        background: var(--po-surface);
        border: 1px solid var(--po-border);
        border-radius: 10px;
        box-shadow: var(--po-shadow);
        overflow: hidden;
        margin-bottom: 14px;
    }
    .po-header::before {
        content: "";
        display: block;
        height: 4px;
        background: var(--po-stripe);
    }
    .po-header-inner {
        padding: 16px 22px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        flex-wrap: wrap;
    }
    .po-eyebrow {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: var(--po-muted);
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 4px;
    }
    .po-holiday-pill {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 2px 9px;
        border-radius: 999px;
        background: #fef2f2;
        color: #b91c1c;
        border: 1px solid rgba(185, 28, 28, 0.25);
    }
    .po-header h1 {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 24px !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        color: var(--po-text) !important;
        line-height: 1.2 !important;
    }
    .po-header p {
        margin: 4px 0 0 0 !important;
        font-size: 13.5px !important;
        color: var(--po-muted) !important;
    }
    .po-logo-wrap {
        background: #ffffff;
        padding: 6px 12px;
        border-radius: 8px;
        border: 1px solid var(--po-border);
        display: flex;
        align-items: center;
    }
    .po-logo-wrap img {
        height: 46px;
        width: auto;
        object-fit: contain;
        display: block;
    }

    /* 3-Step Horizontal Progress Stepper */
    .po-stepper {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-bottom: 14px;
    }
    .po-step {
        background: var(--po-surface);
        border: 1px solid var(--po-border);
        border-radius: 8px;
        padding: 9px 14px;
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 13px;
        font-weight: 600;
        color: var(--po-muted);
    }
    .po-step.done {
        border-color: var(--po-primary-soft);
        color: var(--po-text);
    }
    .po-step.active {
        border-color: var(--po-primary);
        background: var(--po-primary-tint);
        color: var(--po-text);
    }
    .po-step-num {
        width: 22px;
        height: 22px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 11.5px;
        font-weight: 700;
        background: var(--po-pill-bg);
        color: var(--po-muted);
        flex-shrink: 0;
    }
    .po-step.done .po-step-num,
    .po-step.active .po-step-num {
        background: var(--po-primary);
        color: #ffffff;
    }

    @media (max-width: 640px) {
        .po-stepper {
            grid-template-columns: 1fr;
            gap: 6px;
        }
    }

    /* Cards & Containers */
    [data-testid="stVerticalBlockBorderWrapper"],
    [class*="st-key-po_card_"] {
        background-color: var(--po-surface) !important;
        border-color: var(--po-border) !important;
        border-radius: 10px !important;
        box-shadow: var(--po-shadow);
    }

    /* Top-right Theme Switcher Alignment */
    .st-key-theme_segmented_control [data-testid="stButtonGroup"],
    .st-key-theme_segmented_control [data-testid="stButtonGroup"] > div {
        display: flex !important;
        justify-content: flex-end !important;
        width: 100% !important;
    }

    /* Theme-aware Radio Accent (Streamlit 1.68 React Aria + BaseWeb fallback) */
    [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child,
    [data-testid="stRadio"] [data-selected="true"] > div > div:first-child,
    [data-testid="stRadio"] label:has(input:checked) > div > div:first-child,
    [data-baseweb="radio"]:has(input:checked) > div:first-child {
        background-color: var(--po-primary) !important;
        border-color: var(--po-primary) !important;
    }

    /* Precision KPI Metric Cards */
    [data-testid="stMetric"] {
        background: var(--po-surface);
        border: 1px solid var(--po-border);
        border-top: 3px solid var(--po-kpi-1);
        border-radius: 9px;
        padding: 14px 18px !important;
        box-shadow: var(--po-shadow);
    }
    [data-testid="stColumn"]:nth-of-type(2) [data-testid="stMetric"],
    [data-testid="column"]:nth-of-type(2) [data-testid="stMetric"] {
        border-top-color: var(--po-kpi-2);
    }
    [data-testid="stColumn"]:nth-of-type(3) [data-testid="stMetric"],
    [data-testid="column"]:nth-of-type(3) [data-testid="stMetric"] {
        border-top-color: var(--po-kpi-3);
    }
    [data-testid="stMetricLabel"] p {
        font-size: 11.5px !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: var(--po-muted) !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
        font-weight: 600 !important;
        color: var(--po-text) !important;
    }

    /* Primary Button Polish (including form submit buttons) */
    button[kind="primary"],
    button[kind="primaryFormSubmit"],
    button[data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: var(--po-primary) !important;
        border-color: var(--po-primary) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
    }
    button[kind="primary"]:hover,
    button[kind="primaryFormSubmit"]:hover,
    button[data-testid="stBaseButton-primary"]:hover,
    button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background-color: var(--po-primary-hover) !important;
        border-color: var(--po-primary-hover) !important;
    }
"""

LIGHT_VARS = """
    :root {
        --po-surface: #ffffff;
        --po-border: #d8e1ea;
        --po-text: #141a21;
        --po-muted: #526273;
        --po-primary: #1d4ed8;
        --po-primary-hover: #1e40af;
        --po-primary-soft: rgba(29, 78, 216, 0.35);
        --po-primary-tint: rgba(29, 78, 216, 0.06);
        --po-pill-bg: #e2e8f0;
        --po-stripe: linear-gradient(90deg, #1d4ed8 0%, #1d4ed8 46%, #c89b3c 50%, #b91c1c 54%, #b91c1c 100%);
        --po-kpi-1: #1d4ed8;
        --po-kpi-2: #0f766e;
        --po-kpi-3: #b91c1c;
        --po-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .stApp {
        background: radial-gradient(circle at top right, #e2ecf5 0%, #eef3f7 55%, #f6f9fb 100%) !important;
    }
"""

DARK_VARS = """
    :root {
        --po-surface: #1e293b;
        --po-border: #334155;
        --po-text: #f8fafc;
        --po-muted: #94a3b8;
        --po-primary: #3b82f6;
        --po-primary-hover: #2563eb;
        --po-primary-soft: rgba(59, 130, 246, 0.45);
        --po-primary-tint: rgba(59, 130, 246, 0.12);
        --po-pill-bg: #334155;
        --po-stripe: linear-gradient(90deg, #3b82f6 0%, #3b82f6 46%, #e0b354 50%, #ef4444 54%, #ef4444 100%);
        --po-kpi-1: #3b82f6;
        --po-kpi-2: #10b981;
        --po-kpi-3: #f59e0b;
        --po-shadow: 0 2px 10px rgba(0, 0, 0, 0.28);
    }
    .stApp {
        background: radial-gradient(circle at top right, #172554 0%, #0f172a 50%, #0b1120 100%) !important;
        color: #f8fafc !important;
    }
    [data-testid="stHeader"] {
        background-color: rgba(15, 23, 42, 0.92) !important;
        border-bottom: 1px solid #1e293b;
    }
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] span,
    [data-testid="stHeader"] svg {
        color: #e2e8f0 !important;
        fill: #e2e8f0 !important;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp label,
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li {
        color: #f8fafc !important;
    }
    .stApp [data-testid="stCaptionContainer"] p {
        color: #94a3b8 !important;
    }
    .stTextInput [data-baseweb="input"],
    .stTextInput [data-baseweb="base-input"],
    .stTextArea [data-baseweb="textarea"],
    .stTextArea [data-baseweb="base-input"],
    [data-testid="stDateInput"] [data-testid="stDateInputField"],
    [data-testid="stDateInput"] [data-testid="stDateInputFieldsScroller"],
    [data-testid="stDateInput"] [data-baseweb="input"],
    [data-testid="stDateInput"] [data-baseweb="base-input"],
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background-color: #0f172a !important;
        color: #f8fafc !important;
        border-color: #475569 !important;
    }
    .stTextInput input,
    .stTextArea textarea,
    [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] input {
        background-color: #0f172a !important;
        color: #f8fafc !important;
        -webkit-text-fill-color: #f8fafc !important;
        border-color: #475569 !important;
    }
    [data-testid="stDateInput"] [data-testid="stDateInputField"] *,
    [data-testid="stSelectbox"] [role="combobox"] * {
        color: #f8fafc !important;
        -webkit-text-fill-color: #f8fafc !important;
    }
    [data-testid="stDateInput"] button,
    [data-testid="stSelectbox"] button {
        background-color: transparent !important;
        color: #94a3b8 !important;
    }
    [data-testid="stDateInputCalendar"],
    [data-testid="stSelectboxVirtualDropdown"],
    [data-testid="stSelectboxVirtualDropdown"] [role="listbox"] {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border-color: #334155 !important;
    }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"] {
        background-color: #1e293b !important;
        color: #f8fafc !important;
    }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
    [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {
        background-color: #334155 !important;
        color: #ffffff !important;
    }
    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder,
    [data-testid="stDateInput"] input::placeholder,
    [data-testid="stSelectbox"] input::placeholder {
        color: #94a3b8 !important;
        -webkit-text-fill-color: #94a3b8 !important;
        opacity: 1 !important;
    }
    [data-testid="stDateInput"] svg,
    [data-testid="stSelectbox"] svg,
    [data-testid="stTooltipIcon"] svg {
        color: #94a3b8 !important;
        fill: #94a3b8 !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #0f172a !important;
        border-color: #475569 !important;
    }
    [data-testid="stFileUploaderDropzone"] div {
        background-color: transparent !important;
        border-color: #334155 !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border-color: #475569 !important;
    }
    [data-testid="stFileUploaderDropzone"] svg {
        color: #cbd5e1 !important;
        fill: #cbd5e1 !important;
    }
    [data-testid="stFileUploaderFile"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 6px !important;
    }
    [data-testid="stFileUploaderFile"] * {
        color: #f1f5f9 !important;
    }
    [data-testid="stExpander"] {
        background-color: #1e293b !important;
        border-color: #334155 !important;
        border-radius: 8px !important;
    }
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] details summary,
    [data-testid="stExpander"] details[open] > summary,
    [data-testid="stExpander"] details summary:hover,
    [data-testid="stExpander"] details summary:focus {
        background-color: #1e293b !important;
        color: #f8fafc !important;
    }
    [data-testid="stExpander"] details summary svg {
        color: #cbd5e1 !important;
        fill: #cbd5e1 !important;
    }
    [data-testid="stCheckbox"] label > div[role="checkbox"],
    .stToggle [data-baseweb="checkbox"] > div:first-child {
        background-color: #334155 !important;
        border: 1px solid #475569 !important;
    }
    [data-testid="stPopoverBody"] {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
    }
    [data-testid="stPopoverBody"] p,
    [data-testid="stPopoverBody"] li,
    [data-testid="stPopoverBody"] strong {
        color: #f8fafc !important;
    }
    [data-testid="stButtonGroup"] button,
    [data-testid="stSegmentedControl"] button {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
        border-color: #334155 !important;
    }
    [data-testid="stButtonGroup"] button *,
    [data-testid="stSegmentedControl"] button * {
        color: #e2e8f0 !important;
    }
    [data-testid="stButtonGroup"] button[data-selected="true"],
    [data-testid="stButtonGroup"] button[aria-pressed="true"],
    [data-testid="stButtonGroup"] button[aria-checked="true"],
    [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
    [data-testid="stSegmentedControl"] button[aria-checked="true"],
    [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] {
        background-color: #3b82f6 !important;
        color: #ffffff !important;
        border-color: #3b82f6 !important;
    }
    [data-testid="stButtonGroup"] button[data-selected="true"] *,
    [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
    [data-testid="stButtonGroup"] button[aria-checked="true"] * {
        color: #ffffff !important;
    }
    button[kind="secondary"],
    button[kind="secondaryFormSubmit"],
    button[data-testid="stBaseButton-secondary"],
    button[data-testid="stBaseButton-secondaryFormSubmit"] {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border-color: #475569 !important;
    }
    button[kind="secondary"]:hover,
    button[kind="secondaryFormSubmit"]:hover,
    button[data-testid="stBaseButton-secondary"]:hover,
    button[data-testid="stBaseButton-secondaryFormSubmit"]:hover {
        background-color: #334155 !important;
    }
"""

HOLIDAY_VARS = """
    :root {
        --po-surface: #ffffff;
        --po-border: #cfe0d6;
        --po-text: #13251d;
        --po-muted: #476355;
        --po-primary: #14532d;
        --po-primary-hover: #166534;
        --po-primary-soft: rgba(20, 83, 45, 0.35);
        --po-primary-tint: rgba(20, 83, 45, 0.06);
        --po-pill-bg: #dceae2;
        --po-stripe: linear-gradient(90deg, #14532d 0%, #14532d 35%, #c89b3c 50%, #b91c1c 65%, #b91c1c 100%);
        --po-kpi-1: #14532d;
        --po-kpi-2: #c89b3c;
        --po-kpi-3: #b91c1c;
        --po-shadow: 0 2px 10px rgba(20, 83, 45, 0.06);
    }
    .stApp {
        background: linear-gradient(180deg, #e7f1ec 0%, #f4f8f5 45%, #fbfcfa 100%) !important;
    }
    .po-snow-layer {
        position: fixed;
        inset: 0;
        pointer-events: none;
        overflow: hidden;
        z-index: 9999;
    }
    .po-flake {
        position: absolute;
        top: -24px;
        color: #8ab89f;
        opacity: 0.42;
        user-select: none;
        animation: po-snowfall linear infinite;
    }
    @keyframes po-snowfall {
        0% { transform: translateY(-24px) translateX(0px) rotate(0deg); opacity: 0; }
        10% { opacity: 0.5; }
        90% { opacity: 0.4; }
        100% { transform: translateY(105vh) translateX(24px) rotate(360deg); opacity: 0; }
    }
"""

HOLIDAY_SNOW_HTML = (
    '<div class="po-snow-layer" aria-hidden="true">'
    + "".join(
        f'<span class="po-flake" style="left:{(i * 5.7) % 98:.1f}%;'
        f"font-size:{11 + (i % 4) * 3}px;"
        f"animation-duration:{10 + (i % 6) * 2}s;"
        f'animation-delay:-{(i * 1.3) % 12:.1f}s;">'
        f"{'❄' if i % 3 == 0 else ('❅' if i % 3 == 1 else '✦')}</span>"
        for i in range(18)
    )
    + "</div>"
)


@st.cache_data(show_spinner=False)
def get_base64_image(image_path: str) -> str:
    """Encode a local PNG asset as a base64 data URI (cached across reruns)."""
    path = Path(image_path)
    if path.exists():
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    return ""


def render_theme_and_header(logo_path: Path) -> ThemeKey:
    """Render 3-mode theme switcher (Light / Dark / Holiday), CSS, and application header."""
    if "ui_theme_label" not in st.session_state:
        st.session_state.ui_theme_label = "☀️ Light"
    if "holiday_snow_shown" not in st.session_state:
        st.session_state.holiday_snow_shown = False

    guide_col, _, theme_col = st.columns([1.8, 4.0, 4.2])
    with guide_col:
        with st.popover("❓ Quick Guide"):
            st.markdown(
                """
1. Enter a **PO Number** and **Expected Date** in Step 1 (optional—you can update these anytime after extraction).
2. Upload a **PDF, Image, Excel, or CSV** or paste raw order text in Step 2.
3. Click **Process Order & Generate CSV**, review any pre-export checks, and download.
"""
            )
    with theme_col:
        selected_label = st.segmented_control(
            "Theme",
            options=list(THEME_OPTIONS.keys()),
            default=st.session_state.ui_theme_label,
            label_visibility="collapsed",
            key="theme_segmented_control",
        )
        if selected_label in THEME_OPTIONS:
            st.session_state.ui_theme_label = selected_label

    theme_key: ThemeKey = THEME_OPTIONS.get(st.session_state.ui_theme_label, "light")

    if theme_key == "holiday" and not st.session_state.holiday_snow_shown:
        st.snow()
        st.session_state.holiday_snow_shown = True
    elif theme_key != "holiday":
        st.session_state.holiday_snow_shown = False

    theme_vars = (
        DARK_VARS
        if theme_key == "dark"
        else (HOLIDAY_VARS if theme_key == "holiday" else LIGHT_VARS)
    )
    st.markdown(f"<style>{BASE_CSS}\n{theme_vars}</style>", unsafe_allow_html=True)
    if theme_key == "holiday":
        st.markdown(HOLIDAY_SNOW_HTML, unsafe_allow_html=True)

    logo_src = get_base64_image(str(logo_path))
    st.markdown(build_header_html(theme_key, logo_src), unsafe_allow_html=True)
    return theme_key


def build_header_html(theme_key: ThemeKey, logo_src: str = "") -> str:
    """Build single-line zero-indentation hero header HTML so CommonMark never parses code blocks."""
    logo_html = (
        f'<div class="po-logo-wrap"><img src="{logo_src}" alt="Company Logo"></div>'
        if logo_src
        else ""
    )
    holiday_pill = (
        '<span class="po-holiday-pill">🎄 Season\'s Greetings</span>'
        if theme_key == "holiday"
        else ""
    )
    return (
        '<div class="po-header">'
        '<div class="po-header-inner">'
        "<div>"
        f'<div class="po-eyebrow"><span>PROCUREMENT UTILITY</span>{holiday_pill}</div>'
        "<h1>NetSuite PO Import Generator</h1>"
        "<p>Convert vendor quotes, confirmations, and spreadsheets into NetSuite-ready CSV imports</p>"
        "</div>"
        f"{logo_html}"
        "</div>"
        "</div>"
    )


def render_progress_stepper(*, has_order_input: bool, has_results: bool) -> None:
    """Render a compact 3-step horizontal workflow progress bar."""
    if has_results:
        s1, s2, s3 = "done", "done", "active"
    elif has_order_input:
        s1, s2, s3 = "done", "active", ""
    else:
        s1, s2, s3 = "active", "", ""

    st.markdown(
        '<div class="po-stepper" aria-label="Workflow Progress">'
        f'<div class="po-step {s1}"><span class="po-step-num">1</span> PO Details</div>'
        f'<div class="po-step {s2}"><span class="po-step-num">2</span> Order Input</div>'
        f'<div class="po-step {s3}"><span class="po-step-num">3</span> Review &amp; Export</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_config_expander(
    settings: AppSettings,
    mappings_path: Path,
    on_clear: Callable[[], None],
) -> str:
    """Render Special Instructions & Manage Mappings tabs; return custom instructions text."""
    with st.expander("⚙️ Configuration & Settings", expanded=False):
        tab1, tab2 = st.tabs(["📝 Special Instructions", "🛠️ Manage Mappings"])

        with tab1:
            st.markdown(
                "💡 *Note: Updating the PR # column will automatically recalculate "
                "Customer/Project and WBS Task.*"
            )
            custom_instructions = st.text_area(
                "Additional rules for this order:",
                placeholder="e.g. Convert all instances of 200 to 100-2 in PR #",
                height=80,
                on_change=on_clear,
            )

        with tab2:
            st.markdown(
                "Add, remove, or edit keyword mappings. Click **Save** to sync with GitHub."
            )
            current_map_data = [
                {
                    "PR Keyword": k,
                    "Customer/Project": v.get("Customer/Project", ""),
                    "Custom WBS Task": v.get("Custom WBS Task", ""),
                }
                for k, v in st.session_state.pr_mappings.items()
            ]
            mappings_df = pd.DataFrame(
                current_map_data,
                columns=["PR Keyword", "Customer/Project", "Custom WBS Task"],
            )

            edited_mappings_df = st.data_editor(
                mappings_df,
                num_rows="dynamic",
                width="stretch",
                key=f"mappings_editor_{st.session_state.mapping_version}",
            )

            if st.button("💾 Save Changes", type="primary", width="stretch"):
                new_mappings: dict[str, dict[str, str]] = {}
                for _, row in edited_mappings_df.iterrows():
                    kw_raw = row.get("PR Keyword")
                    cp_raw = row.get("Customer/Project")
                    wbs_raw = row.get("Custom WBS Task")
                    if pd.notna(kw_raw) and pd.notna(cp_raw) and pd.notna(wbs_raw):
                        kw = str(kw_raw).strip()
                        cp = str(cp_raw).strip()
                        wbs = str(wbs_raw).strip()
                        if kw and cp and wbs and kw.lower() != "nan":
                            new_mappings[kw] = {
                                "Customer/Project": cp,
                                "Custom WBS Task": wbs,
                            }

                if new_mappings:
                    st.session_state.pr_mappings = new_mappings
                    ok, err = save_pr_mappings(
                        new_mappings,
                        local_path=mappings_path,
                        repo=settings.effective_data_repo,
                        branch=settings.effective_data_branch,
                        token=settings.github_token,
                    )
                    if ok:
                        st.session_state.mapping_version += 1
                        st.toast("Mappings updated and synced!", icon="✅")
                    elif err:
                        st.error(err)
                else:
                    st.error("⚠️ No valid mapping rows detected to save.")

    return custom_instructions


def _notify_step1_metadata_updated() -> None:
    """Fire a contextual toast when Step 1 metadata is edited while Step 3 is active."""
    if st.session_state.get("processed_df") is not None:
        st.toast("Order metadata updated in Step 3.", icon="✅")


def render_step1_po_details(
    on_clear: Callable[[], None] | None = None,
) -> tuple[str, date | None]:
    """Render compact 2-column Step 1 PO Number and Expected Date inputs with contextual edit toast."""
    _ = on_clear  # Retained as optional parameter for backwards compatibility.
    with st.container(border=True, key="po_card_step1"):
        st.subheader("Step 1 · PO Details")
        col_po, col_date = st.columns(2)
        with col_po:
            po_number = st.text_input(
                "PO Number (Optional)",
                placeholder="Example: PO1001",
                help="Enter or update the Purchase Order number anytime — updates Step 3 live without re-running AI.",
                on_change=_notify_step1_metadata_updated,
            )
        with col_date:
            expected_date = st.date_input(
                "Expected Date (Optional)",
                value=None,
                help="Select or update the expected date anytime — updates Step 3 live without re-running AI.",
                on_change=_notify_step1_metadata_updated,
            )
    return po_number, expected_date


def render_step2_order_input(on_clear: Callable[[], None]) -> tuple[str, Any, str]:
    """Render Step 2 file uploader or text area."""
    uploaded_file_obj = None
    text_input = ""
    with st.container(border=True, key="po_card_step2"):
        st.subheader("Step 2 · Order Source")
        input_type = st.radio(
            "Choose how you want to provide order details:",
            ["📁 Upload File (PDF, Image, Excel, CSV)", "📋 Copy & Paste Order Text"],
            horizontal=True,
            on_change=on_clear,
        )
        if input_type == "📁 Upload File (PDF, Image, Excel, CSV)":
            uploaded_file_obj = st.file_uploader(
                "Upload file",
                type=["pdf", "png", "jpg", "jpeg", "xlsx", "xls", "csv"],
                help="Supports PDF invoices, screenshots/images, and quote spreadsheets.",
                on_change=on_clear,
            )
        else:
            text_input = st.text_area(
                "Paste order details here:",
                height=180,
                placeholder="Paste raw order text or copy-pasted invoice content here...",
                on_change=on_clear,
            )
    return input_type, uploaded_file_obj, text_input


def _style_low_confidence(row: pd.Series) -> list[str]:
    try:
        if float(row.get("Confidence Score", 1.0)) < 0.8:
            return ["background-color: rgba(255, 99, 71, 0.4)"] * len(row)
    except (ValueError, TypeError):
        pass
    return [""] * len(row)


def _render_validation_checklist(issues: list[dict[str, Any]]) -> None:
    """Render compact NetSuite pre-export validation status above the download button."""
    if not issues:
        st.success("✅ **Pre-Export Check Passed:** Ready for NetSuite CSV import.")
        return

    errors = [issue for issue in issues if issue["level"] == "error"]
    warnings = [issue for issue in issues if issue["level"] != "error"]

    if errors:
        st.error(
            "🛑 **Action Required Before Export:** "
            + " | ".join(issue["message"] for issue in errors)
        )
    if warnings:
        with st.expander(
            f"⚠️ NetSuite Pre-Export Checks ({len(warnings)} warning(s))",
            expanded=True,
        ):
            for issue in warnings:
                st.markdown(f"- {issue['message']}")


def _render_inline_pr_quick_add(
    *,
    unmapped_values: list[str],
    live_df: pd.DataFrame,
    settings: AppSettings | None,
    mappings_path: Path | None,
) -> None:
    """Allow users to map unrecognized PR # values directly inside Step 3 without re-running AI."""
    if not unmapped_values or settings is None or mappings_path is None:
        return

    with st.expander(
        f"➕ Quick-Add Unmapped PR Mapping ({len(unmapped_values)} unrecognized)",
        expanded=False,
    ):
        with st.form("inline_pr_quick_add_form", clear_on_submit=True):
            col_pr, col_kw = st.columns(2)
            with col_pr:
                selected_pr = st.selectbox(
                    "Unmapped PR #",
                    options=unmapped_values,
                )
            with col_kw:
                custom_kw = st.text_input(
                    "Keyword to match (optional override)",
                    value="",
                    placeholder=f"Defaults to '{selected_pr}'",
                )
            col_cp, col_wbs = st.columns(2)
            with col_cp:
                new_cp = st.text_input(
                    "Customer/Project",
                    placeholder="e.g., Client : Project Name",
                )
            with col_wbs:
                new_wbs = st.text_input(
                    "Custom WBS Task",
                    placeholder="e.g., 100-1 Fabrication",
                )

            save_inline = st.form_submit_button(
                "💾 Save & Apply Mapping",
                type="primary",
                width="stretch",
            )

        if save_inline:
            kw = custom_kw.strip() or selected_pr.strip()
            cp = new_cp.strip()
            wbs = new_wbs.strip()
            if not kw or not cp or not wbs:
                st.error("⚠️ Please provide PR Keyword, Customer/Project, and Custom WBS Task.")
                return

            updated_mappings = dict(st.session_state.pr_mappings)
            updated_mappings[kw] = {
                "Customer/Project": cp,
                "Custom WBS Task": wbs,
            }
            st.session_state.pr_mappings = updated_mappings
            ok, err = save_pr_mappings(
                updated_mappings,
                local_path=mappings_path,
                repo=settings.effective_data_repo,
                branch=settings.effective_data_branch,
                token=settings.github_token,
            )
            if ok:
                st.session_state.mapping_version = st.session_state.get("mapping_version", 0) + 1
                remapped = apply_pr_mappings(live_df, updated_mappings)
                if remapped is not None:
                    st.session_state.processed_df = recalculate_amounts(remapped)
                st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
                st.toast(f"Mapping '{kw}' saved and applied!", icon="✅")
                st.rerun()
            elif err:
                st.error(err)


def _has_pending_editor_changes(editor_state: Any) -> bool:
    """Return True when st.data_editor state contains uncommitted row edits, additions, or deletions."""
    if not isinstance(editor_state, dict):
        return False
    return bool(
        editor_state.get("edited_rows")
        or editor_state.get("added_rows")
        or editor_state.get("deleted_rows")
    )


@st.fragment
def _render_step3_fragment(
    *,
    gemini_client: GeminiClient,
    po_number: str,
    expected_date: str | None,
    settings: AppSettings | None,
    mappings_path: Path | None,
    debug_mode: bool,
    on_clear: Callable[[], None],
    theme_key: ThemeKey = "light",
) -> None:
    """Fragment-isolated Step 3 review UI with live metric recalculation and pre-export checks."""
    df: pd.DataFrame | None = st.session_state.processed_df
    if df is None:
        return

    if debug_mode and st.session_state.raw_ai_output:
        with st.expander("🐞 Debug Mode: Raw AI API Output", expanded=True):
            fallback_notes = st.session_state.get("fallback_notes", [])
            if fallback_notes:
                st.caption("Fallback chain notes: " + " → ".join(fallback_notes))
            st.json(st.session_state.raw_ai_output)

    st.subheader("Step 3 · Review & Export")

    # Apply Step 1 PO Number & Expected Date reactively without wiping extracted rows.
    synced_df = apply_order_metadata(
        df,
        po_number=po_number,
        expected_date=expected_date,
    )
    assert synced_df is not None

    # Reserve top slots for live metrics and validation banners populated after editor runs.
    metrics_container = st.container()
    validation_container = st.container()
    quick_add_container = st.container()

    # AI Quick Edits (routed through unified GeminiClient fallback chain)
    with st.container(border=True, key="po_card_quick_edit"):
        st.markdown("✨ **AI Quick Edits**")
        st.markdown(
            "Type a natural language command to modify the table below "
            "(e.g., *'Change Qty to 5 for all items containing Widget'* or *'Set WBS to 100-1'*)."
        )
        with st.form("quick_edit_form", clear_on_submit=True):
            col_input, col_submit = st.columns([4, 1])
            with col_input:
                edit_prompt = st.text_input(
                    "Edit command:",
                    placeholder="e.g., Set Cost Price to 0 for Line Item 1B",
                    label_visibility="collapsed",
                )
            with col_submit:
                submit_edit = st.form_submit_button(
                    "Apply Edit",
                    type="secondary",
                    width="stretch",
                )

        if submit_edit and edit_prompt:
            with st.spinner("Executing command..."):
                try:
                    cmd, _model_used = gemini_client.parse_quick_edit(
                        edit_prompt,
                        list(synced_df.columns),
                    )
                    updated_df = apply_quick_edit(synced_df, cmd, st.session_state.pr_mappings)
                    st.session_state.processed_df = updated_df
                    st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
                    st.rerun(scope="fragment")
                except GeminiFallbackExhaustedError:
                    st.error("⏳ Server busy across all backup models. Please wait and try again.")
                except Exception as exc:
                    st.error(
                        f"⚠️ Failed to apply edit. Please try rewording your prompt. Error: {exc}"
                    )

    # Interactive Data Editor
    editor_key = f"order_data_editor_{st.session_state.get('editor_version', 0)}"
    with st.container(border=True, key="po_card_editor"):
        st.markdown(
            "💡 **Tip:** Double-click any cell to edit values before downloading. "
            "Rows highlighted in red indicate a low AI confidence score (< 0.8)."
        )
        display_df = synced_df.copy()
        if "Confidence Score" in display_df.columns:
            display_df["Confidence Score"] = pd.to_numeric(
                display_df["Confidence Score"], errors="coerce"
            ).fillna(1.0)

        column_config = {
            "Qty": st.column_config.NumberColumn("Qty", min_value=0, step=1),
            "Cost Price": st.column_config.NumberColumn("Cost Price", format="$%.2f"),
            "Amount": st.column_config.NumberColumn("Amount", format="$%.2f", disabled=True),
            "Confidence Score": st.column_config.NumberColumn(
                "Confidence Score", format="%.2f", disabled=True
            ),
        }
        styled_df = display_df.style.apply(_style_low_confidence, axis=1)
        edited_df = st.data_editor(
            styled_df,
            width="stretch",
            num_rows="dynamic",
            hide_index=True,
            disabled=["Confidence Score", "Amount"],
            column_config=column_config,
            key=editor_key,
        )

    # Recalculate amounts, PR mappings, and metadata live from manual edits
    live_df = recalculate_amounts(edited_df)
    live_df = apply_pr_mappings(live_df, st.session_state.pr_mappings)
    live_df = apply_order_metadata(
        live_df,
        po_number=po_number,
        expected_date=expected_date,
    )
    assert live_df is not None

    # Persist manual grid edits immediately so Step 1 reruns never wipe edits and Amount updates live.
    if _has_pending_editor_changes(st.session_state.get(editor_key)):
        st.session_state.processed_df = live_df.copy()
        st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
        st.rerun(scope="fragment")

    # Populate top KPI metrics from live_df so manual edits reflect immediately
    with metrics_container:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(label="Total Line Items", value=len(live_df))
        with col2:
            try:
                total_val = (
                    pd.to_numeric(live_df["Qty"], errors="coerce").fillna(0.0)
                    * pd.to_numeric(live_df["Cost Price"], errors="coerce").fillna(0.0)
                ).sum()
                st.metric(label="Total Order Value", value=f"${total_val:,.2f}")
            except Exception:
                st.metric(label="Total Order Value", value="N/A")
        with col3:
            shipping_val = st.session_state.get("shipping_cost")
            if shipping_val is not None:
                try:
                    st.metric(label="Shipping Cost", value=f"${float(shipping_val):,.2f}")
                except (ValueError, TypeError):
                    st.metric(label="Shipping Cost", value=str(shipping_val))
            else:
                st.metric(label="Shipping Cost", value="None detected")

    # Populate NetSuite pre-export validation checks & inline PR quick-add
    issues = validate_export_dataframe(
        live_df,
        po_number=po_number,
        mappings=st.session_state.pr_mappings,
    )
    with validation_container:
        _render_validation_checklist(issues)

    unmapped_vals = extract_unmapped_pr_values(live_df, st.session_state.pr_mappings.keys())
    with quick_add_container:
        _render_inline_pr_quick_add(
            unmapped_values=unmapped_vals,
            live_df=live_df,
            settings=settings,
            mappings_path=mappings_path,
        )

    # Sanitize once at export time
    export_df = sanitize_dataframe(live_df)
    assert export_df is not None
    export_df = export_df.drop(columns=["Confidence Score"], errors="ignore")

    csv_buffer = io.BytesIO()
    export_df.to_csv(csv_buffer, index=False)
    file_prefix = sanitize_filename_prefix(po_number)
    dl_label = (
        "🎁 Download NetSuite CSV File"
        if theme_key == "holiday"
        else "📥 Download NetSuite CSV File"
    )

    col_dl, col_sync, col_reset = st.columns([2, 1.3, 1])
    with col_dl:
        st.download_button(
            label=dl_label,
            data=csv_buffer.getvalue(),
            file_name=f"{file_prefix}_NetSuite_Import.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with col_sync:
        if st.button("🔄 Refresh Grid Values", width="stretch"):
            st.session_state.processed_df = live_df
            st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
            st.rerun(scope="fragment")
    with col_reset:
        if st.button("🆕 Start Next Order", width="stretch"):
            on_clear()
            st.rerun()


def render_step3_results(
    *,
    gemini_client: GeminiClient,
    po_number: str,
    debug_mode: bool,
    on_clear: Callable[[], None],
    expected_date: str | None = None,
    settings: AppSettings | None = None,
    mappings_path: Path | None = None,
    theme_key: ThemeKey = "light",
) -> None:
    """Render Step 3 metrics, pre-export checks, inline PR quick-add, editor, and CSV download."""
    if st.session_state.processed_df is None:
        return
    _render_step3_fragment(
        gemini_client=gemini_client,
        po_number=po_number,
        expected_date=expected_date,
        settings=settings,
        mappings_path=mappings_path,
        debug_mode=debug_mode,
        on_clear=on_clear,
        theme_key=theme_key,
    )


def render_session_audit_log() -> None:
    """Render the in-session audit history table and sanitized CSV download."""
    if not st.session_state.audit_history:
        return

    with st.expander("📜 Session Audit Log & History"):
        st.markdown("Overview of all orders processed during this session:")
        history_df = pd.DataFrame(st.session_state.audit_history)
        st.dataframe(history_df, width="stretch", hide_index=True)

        sanitized_hist = sanitize_dataframe(history_df)
        assert sanitized_hist is not None
        hist_buffer = io.BytesIO()
        sanitized_hist.to_csv(hist_buffer, index=False)

        col_hist_dl, col_hist_clear = st.columns([2, 1])
        with col_hist_dl:
            st.download_button(
                label="📥 Download Local Audit Log (CSV)",
                data=hist_buffer.getvalue(),
                file_name=f"Audit_Log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_hist_clear:
            if st.button("🗑️ Clear Local Audit Log", width="stretch"):
                st.session_state.audit_history = []
                st.rerun()
