"""Application settings, Streamlit Secrets loading, and combo-split parsing."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from netsuite_po.schemas import ComboSplitRule
from netsuite_po.storage import GitHubRepoConfig
from netsuite_po.ui_auth import require_authentication

__all__ = [
    "AppSettings",
    "SecretsSyntaxError",
    "get_secret",
    "load_combo_splits",
    "load_settings",
    "parse_combo_splits",
    "require_authentication",
]


class SecretsSyntaxError(RuntimeError):
    """Raised when .streamlit/secrets.toml contains invalid TOML syntax."""


def _is_toml_decode_error(exc: Exception) -> bool:
    if isinstance(exc, tomllib.TOMLDecodeError):
        return True
    name = type(exc).__name__.lower()
    return "tomldecodeerror" in name or ("toml" in name and "decode" in name)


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


def _normalize_combo_entries(raw_config: Any) -> list[Any]:
    """Coerce raw combo-split input (JSON string, dict, rule, or list) into a list of entries."""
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

    if isinstance(parsed, (ComboSplitRule, dict)):
        return [parsed]
    return parsed if isinstance(parsed, list) else []


def _parse_single_combo_entry(entry: Any) -> ComboSplitRule | None:
    if isinstance(entry, ComboSplitRule):
        return entry
    if not isinstance(entry, dict):
        return None
    try:
        return ComboSplitRule.model_validate(entry)
    except ValidationError:
        return None


def parse_combo_splits(raw_config: Any) -> list[ComboSplitRule]:
    """Normalize combo-split configuration from JSON string, list, or dict."""
    rules: list[ComboSplitRule] = []
    for entry in _normalize_combo_entries(raw_config):
        parsed = _parse_single_combo_entry(entry)
        if parsed is not None:
            rules.append(parsed)
    return rules


def _read_combo_splits_file(file_path: Path | str | None) -> list[ComboSplitRule]:
    if file_path is None:
        return []
    path = Path(file_path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return parse_combo_splits(data)
    except Exception:
        return []


def load_combo_splits(
    secret_config: Any = None,
    local_path: Path | str | None = None,
    *,
    fallback_path: Path | str | None = None,
) -> list[ComboSplitRule]:
    """Load combo split rules from secrets, then local combo_splits.json, then example fallback."""
    rules = parse_combo_splits(secret_config)
    if rules:
        return rules

    if local_path is not None and Path(local_path).exists():
        return _read_combo_splits_file(local_path)
    return _read_combo_splits_file(fallback_path)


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

    @property
    def github_config(self) -> GitHubRepoConfig | None:
        if not self.effective_data_repo or not self.github_token:
            return None
        return GitHubRepoConfig(
            repo=self.effective_data_repo,
            branch=self.effective_data_branch,
            token=self.github_token,
        )


def load_settings(
    *,
    combo_splits_path: Path | str | None = None,
    combo_splits_fallback_path: Path | str | None = None,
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
        combo_splits=load_combo_splits(
            raw_combo,
            local_path=combo_splits_path,
            fallback_path=combo_splits_fallback_path,
        ),
    )
