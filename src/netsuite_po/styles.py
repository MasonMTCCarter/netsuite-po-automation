"""Theme definitions and CSS styles for the NetSuite PO Import Generator UI."""

from __future__ import annotations

from typing import Literal

ThemeKey = Literal["light", "dark", "holiday"]

THEME_OPTIONS: dict[str, ThemeKey] = {
    "☀️ Light": "light",
    "🌙 Dark": "dark",
    "🎄 Holiday": "holiday",
}

PUBLIC_THEME_OPTIONS: dict[str, ThemeKey] = {
    "☀️ Light": "light",
    "🌙 Dark": "dark",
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


def get_theme_css(theme_key: ThemeKey) -> str:
    """Return the combined base and theme-specific CSS stylesheet."""
    theme_vars = {
        "dark": DARK_VARS,
        "holiday": HOLIDAY_VARS,
        "light": LIGHT_VARS,
    }.get(theme_key, LIGHT_VARS)
    return f"<style>{BASE_CSS}\n{theme_vars}</style>"
