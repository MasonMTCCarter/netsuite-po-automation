"""Light-mode CSS styles for the NetSuite PO Import Generator UI."""

from __future__ import annotations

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

    /* Radio Accent (Streamlit React Aria + BaseWeb fallback) */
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


def get_theme_css() -> str:
    """Return the combined base and light-mode CSS stylesheet."""
    return f"<style>{BASE_CSS}\n{LIGHT_VARS}</style>"
