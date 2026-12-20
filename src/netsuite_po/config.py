"""Application settings, Streamlit Secrets loading, and password authentication."""

from __future__ import annotations

import hmac
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from netsuite_po.schemas import ComboSplitRule


class SecretsSyntaxError(RuntimeError):
    """Raised when .streamlit/secrets.toml contains invalid TOML syntax."""


def _is_toml_decode_error(exc: Exception) -> bool:
    if isinstance(exc, tomllib.TOMLDecodeError):
        return True
    name = type(exc).__name__.lower()
    return "tomldecodeerror" in name or "toml" in name and "decode" in name


def _is_missing_secret_error(exc: Exception) -> bool:
    if isinstance(exc, (FileNotFoundError, KeyError)):
        return True
    return "secretnotfound" in type(exc).__name__.lower()


def get_secret(key: str, default: Any = None, *, secrets_source: Any | None = None) -> Any:
    """Read a key from Streamlit secrets without swallowing TOML syntax errors."""
    if secrets_source is None:
        import streamlit as st

        secrets_source = st.secrets

    try:
        return secrets_source.get(key, default)
    except Exception as exc:
        if _is_toml_decode_error(exc):
            raise SecretsSyntaxError(
                f"Invalid TOML syntax in .streamlit/secrets.toml: {exc}"
            ) from exc
        if _is_missing_secret_error(exc):
            return default
        raise


def parse_combo_splits(raw_config: Any) -> list[ComboSplitRule]:
    """Normalize combo-split configuration from JSON string, list, or dict."""
    if not raw_config:
        return []

    parsed: Any = raw_config
    if isinstance(raw_config, str):
        stripped = raw_config.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return []

    if isinstance(parsed, ComboSplitRule):
        return [parsed]
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    rules: list[ComboSplitRule] = []
    for entry in parsed:
        if isinstance(entry, ComboSplitRule):
            rules.append(entry)
            continue
        if not isinstance(entry, dict):
            continue
        try:
            rules.append(ComboSplitRule.model_validate(entry))
        except ValidationError:
            continue
    return rules


def load_combo_splits(
    secret_config: Any = None,
    local_path: Path | str | None = None,
) -> list[ComboSplitRule]:
    """Load combo split rules from secrets first, falling back to local combo_splits.json."""
    rules = parse_combo_splits(secret_config)
    if rules:
        return rules

    if local_path is not None:
        path = Path(local_path)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return parse_combo_splits(data)
            except Exception:
                return []
    return []


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


@dataclass(frozen=True)
class AppSettings:
    """Validated runtime settings loaded from Streamlit Secrets and local config."""

    gemini_api_key: str | None = None
    github_token: str | None = None
    github_repo: str | None = None
    github_branch: str = "main"
    github_data_repo: str | None = None
    github_data_branch: str | None = None
    app_password: str | None = None
    company_name: str = ""
    combo_splits: list[ComboSplitRule] = field(default_factory=list)

    @property
    def effective_data_repo(self) -> str | None:
        return self.github_data_repo or self.github_repo

    @property
    def effective_data_branch(self) -> str:
        return self.github_data_branch or self.github_branch or "main"


def load_settings(
    *,
    combo_splits_path: Path | str | None = None,
    secrets_source: Any | None = None,
) -> AppSettings:
    """Load all application settings from Streamlit secrets and optional local config."""
    raw_combo = get_secret("COMBO_SPLITS", None, secrets_source=secrets_source)
    return AppSettings(
        gemini_api_key=_clean_optional_str(
            get_secret("GEMINI_API_KEY", None, secrets_source=secrets_source)
        ),
        github_token=_clean_optional_str(
            get_secret("GITHUB_TOKEN", None, secrets_source=secrets_source)
        ),
        github_repo=_clean_optional_str(
            get_secret("GITHUB_REPO", None, secrets_source=secrets_source)
        ),
        github_branch=_clean_optional_str(
            get_secret("GITHUB_BRANCH", "main", secrets_source=secrets_source)
        )
        or "main",
        github_data_repo=_clean_optional_str(
            get_secret("GITHUB_DATA_REPO", None, secrets_source=secrets_source)
        ),
        github_data_branch=_clean_optional_str(
            get_secret("GITHUB_DATA_BRANCH", None, secrets_source=secrets_source)
        ),
        app_password=_clean_optional_str(
            get_secret("APP_PASSWORD", None, secrets_source=secrets_source)
        ),
        company_name=_clean_optional_str(
            get_secret("COMPANY_NAME", "", secrets_source=secrets_source)
        )
        or "",
        combo_splits=load_combo_splits(raw_combo, local_path=combo_splits_path),
    )


def require_authentication(
    app_password: str | None,
    *,
    logo_path: Path | str | None = None,
) -> None:
    """Gate access behind APP_PASSWORD using hmac.compare_digest; no-op if unset."""
    if not app_password or not str(app_password).strip():
        return

    import base64

    import streamlit as st

    if st.session_state.get("authenticated", False):
        return

    logo_html = ""
    if logo_path is not None:
        path = Path(logo_path)
        if path.exists():
            encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
            logo_html = (
                f'<div style="display:flex;justify-content:center;margin-bottom:14px;">'
                f'<img src="data:image/png;base64,{encoded}" alt="Company Logo" '
                f'style="height:54px;width:auto;object-fit:contain;" /></div>'
            )

    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at top right, #e2ecf5 0%, #eef3f7 55%, #f6f9fb 100%) !important;
            }
            .po-login-stripe {
                height: 4px;
                border-radius: 8px 8px 0 0;
                background: linear-gradient(90deg, #1d4ed8 0%, #1d4ed8 46%, #c89b3c 50%, #b91c1c 54%, #b91c1c 100%);
                margin: -16px -16px 18px -16px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([1, 1.35, 1])
    with center_col:
        st.write("")
        st.write("")
        with st.container(border=True):
            st.markdown(
                '<div class="po-login-stripe"></div>'
                f"{logo_html}"
                '<div style="text-align:center;font-size:1.75rem;line-height:1.25;'
                'margin:0 0 6px 0;font-weight:800;color:#141a21;letter-spacing:-0.02em;">'
                "NetSuite PO Import Generator"
                "</div>"
                '<p style="text-align:center;margin:0 0 16px 0;font-size:13.5px;color:#526273;">'
                "Enter your team password to access the procurement import workspace."
                "</p>",
                unsafe_allow_html=True,
            )
            with st.form("app_auth_form", border=False):
                entered_pw = st.text_input("Application Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

            if submitted:
                if hmac.compare_digest(entered_pw, str(app_password)):
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Incorrect password. Please try again.")

    st.stop()
