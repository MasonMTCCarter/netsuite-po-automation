"""Hardened GitHub Contents API persistence with timeouts, 409 retries, and startup fallback."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

GITHUB_API_TIMEOUT = 15
EXPORT_HISTORY_MAX_ENTRIES = 500


@dataclass(frozen=True)
class GitHubRepoConfig:
    """Connection parameters for GitHub Contents API persistence."""

    repo: str
    branch: str = "main"
    token: str = ""
    timeout: int = GITHUB_API_TIMEOUT
    max_retries: int = 3

    @property
    def is_configured(self) -> bool:
        return bool(self.repo and self.token)


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _extract_github_error_message(response: Any) -> str:
    try:
        return response.json().get("message", "Unknown error")
    except Exception:
        return getattr(response, "text", "Unknown error") or "Unknown error"


def _decode_b64_json(content_b64: str | None) -> Any | None:
    if not content_b64:
        return None
    try:
        decoded = base64.b64decode(content_b64).decode("utf-8")
        return json.loads(decoded)
    except Exception:
        return None


def _read_local_json_dict(local_path: Path | str) -> dict[str, dict[str, str]]:
    path = Path(local_path)
    if not path.exists():
        return {}
    try:
        local_data = json.loads(path.read_text(encoding="utf-8"))
        return local_data if isinstance(local_data, dict) else {}
    except Exception:
        return {}


def fetch_json_from_github(
    config: GitHubRepoConfig,
    file_path: str,
) -> tuple[Any | None, str | None]:
    """Fetch and decode a JSON file from GitHub Contents API with timeout."""
    url = f"https://api.github.com/repos/{config.repo}/contents/{file_path}"
    try:
        res = requests.get(
            url,
            headers=_github_headers(config.token),
            params={"ref": config.branch},
            timeout=config.timeout,
        )
        if res.status_code == 200:
            data = res.json()
            content_b64 = data.get("content")
            if not content_b64:
                return None, None
            decoded = base64.b64decode(content_b64).decode("utf-8")
            return json.loads(decoded), None
        if res.status_code == 404:
            return None, None
        msg = _extract_github_error_message(res)
        return None, f"GitHub API Error ({res.status_code}): {msg}"
    except Exception as exc:
        return None, str(exc)


def load_project_mappings_with_status(
    local_path: Path | str,
    config: GitHubRepoConfig | None = None,
    *,
    fallback_path: Path | str | None = None,
) -> tuple[dict[str, dict[str, str]], str | None]:
    """Load PR mappings from GitHub first, then local JSON, then optional example fallback."""
    warning: str | None = None
    if config is not None and config.is_configured:
        remote_data, err = fetch_json_from_github(config, "project_mappings.json")
        if isinstance(remote_data, dict):
            return remote_data, None
        if err:
            warning = f"Could not load project_mappings.json from GitHub ({err}); using local copy."

    local_file = Path(local_path)
    if local_file.exists():
        return _read_local_json_dict(local_file), warning
    if fallback_path is not None:
        return _read_local_json_dict(fallback_path), warning
    return {}, warning


def load_project_mappings(
    local_path: Path | str,
    config: GitHubRepoConfig | None = None,
    *,
    fallback_path: Path | str | None = None,
) -> dict[str, dict[str, str]]:
    """Load PR mappings from GitHub data repo/branch first, falling back to local/example JSON."""
    mappings, _warning = load_project_mappings_with_status(
        local_path=local_path,
        config=config,
        fallback_path=fallback_path,
    )
    return mappings


def _fetch_remote_state(
    url: str,
    headers: dict[str, str],
    config: GitHubRepoConfig,
) -> tuple[str | None, Any, str | None]:
    """Fetch current SHA and decoded JSON object from GitHub; returns (sha, obj, error)."""
    get_res = requests.get(
        url,
        headers=headers,
        params={"ref": config.branch},
        timeout=config.timeout,
    )
    if get_res.status_code == 200:
        data = get_res.json()
        return data.get("sha"), _decode_b64_json(data.get("content")), None
    if get_res.status_code == 404:
        return None, None, None
    msg = _extract_github_error_message(get_res)
    return None, None, f"GitHub API Error ({get_res.status_code}): {msg}"


def _build_put_payload(
    updated_obj: Any,
    commit_message: str,
    branch: str,
    sha: str | None,
) -> dict[str, Any]:
    content_str = json.dumps(updated_obj, indent=4)
    new_content_b64 = base64.b64encode(content_str.encode("utf-8")).decode("utf-8")
    payload: dict[str, Any] = {
        "message": commit_message,
        "content": new_content_b64,
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha
    return payload


def github_put_json_with_retry(
    config: GitHubRepoConfig,
    file_path: str,
    build_content_fn: Callable[[Any], Any],
    commit_message: str,
) -> tuple[bool, str | None]:
    """Fetch-modify-PUT a JSON file via GitHub Contents API with 409 Conflict retry."""
    url = f"https://api.github.com/repos/{config.repo}/contents/{file_path}"
    headers = _github_headers(config.token)
    last_error: str | None = None

    for attempt in range(config.max_retries):
        try:
            sha, existing_obj, fetch_err = _fetch_remote_state(url, headers, config)
            if fetch_err is not None:
                return False, fetch_err

            payload = _build_put_payload(
                build_content_fn(existing_obj),
                commit_message,
                config.branch,
                sha,
            )
            put_res = requests.put(url, headers=headers, json=payload, timeout=config.timeout)
            if put_res.status_code in (200, 201):
                return True, None

            msg = _extract_github_error_message(put_res)
            last_error = f"GitHub API Error ({put_res.status_code}): {msg}"
            if put_res.status_code == 409 and attempt < config.max_retries - 1:
                continue
            return False, last_error
        except Exception as exc:
            return False, str(exc)

    return False, last_error or "GitHub API Error: max retries exceeded"


def sync_project_mappings_to_github(
    mappings: dict[str, dict[str, str]],
    config: GitHubRepoConfig,
    *,
    file_path: str = "project_mappings.json",
) -> tuple[bool, str | None]:
    """Persist project_mappings.json to GitHub with timeout and 409 retry."""
    return github_put_json_with_retry(
        config=config,
        file_path=file_path,
        build_content_fn=lambda _existing: mappings,
        commit_message="Update project_mappings.json via NetSuite App UI",
    )


def save_project_mappings(
    mappings: dict[str, dict[str, str]],
    *,
    local_path: Path | str,
    config: GitHubRepoConfig | None = None,
) -> tuple[bool, str | None]:
    """Write project_mappings.json locally (best-effort) and sync to GitHub if configured."""
    try:
        path = Path(local_path)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(mappings, fh, indent=4)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        pass

    if config is None or not config.is_configured:
        return True, None

    return sync_project_mappings_to_github(mappings=mappings, config=config)


def sync_export_history_to_github(
    new_entry: dict[str, Any],
    config: GitHubRepoConfig,
    *,
    file_path: str = "export_history.json",
    max_entries: int = EXPORT_HISTORY_MAX_ENTRIES,
) -> tuple[bool, str | None]:
    """Prepend an entry to export_history.json on GitHub, capped at max_entries, with 409 retry."""

    def _build_log(existing: Any) -> list[dict[str, Any]]:
        current_log = list(existing) if isinstance(existing, list) else []
        current_log.insert(0, new_entry)
        return current_log[:max_entries]

    return github_put_json_with_retry(
        config=config,
        file_path=file_path,
        build_content_fn=_build_log,
        commit_message="Audit Log Entry: Processed order via NetSuite App",
    )
