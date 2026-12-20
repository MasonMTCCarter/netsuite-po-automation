"""Hardened GitHub Contents API persistence with timeouts, 409 retries, and startup fallback."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

GITHUB_API_TIMEOUT = 15
AUDIT_LOG_MAX_ENTRIES = 500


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


def fetch_json_from_github(
    repo: str,
    branch: str,
    file_path: str,
    token: str,
    *,
    timeout: int = GITHUB_API_TIMEOUT,
) -> tuple[Any | None, str | None]:
    """Fetch and decode a JSON file from GitHub Contents API with timeout."""
    url = f"https://api.github.com/repos/{repo}/contents/{file_path}"
    try:
        res = requests.get(
            url,
            headers=_github_headers(token),
            params={"ref": branch},
            timeout=timeout,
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


def load_pr_mappings_with_status(
    *,
    local_path: Path | str,
    repo: str | None = None,
    branch: str = "main",
    token: str | None = None,
    timeout: int = GITHUB_API_TIMEOUT,
) -> tuple[dict[str, dict[str, str]], str | None]:
    """Load PR mappings from GitHub first, returning any remote-sync warning on local fallback."""
    warning: str | None = None
    if repo and token:
        remote_data, err = fetch_json_from_github(
            repo=repo,
            branch=branch,
            file_path="pr_mappings.json",
            token=token,
            timeout=timeout,
        )
        if isinstance(remote_data, dict):
            return remote_data, None
        if err:
            warning = f"Could not load pr_mappings.json from GitHub ({err}); using local copy."

    path = Path(local_path)
    if path.exists():
        try:
            local_data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(local_data, dict):
                return local_data, warning
        except Exception:
            return {}, warning
    return {}, warning


def load_pr_mappings(
    *,
    local_path: Path | str,
    repo: str | None = None,
    branch: str = "main",
    token: str | None = None,
    timeout: int = GITHUB_API_TIMEOUT,
) -> dict[str, dict[str, str]]:
    """Load PR mappings from GitHub data repo/branch first, falling back to local JSON."""
    mappings, _warning = load_pr_mappings_with_status(
        local_path=local_path,
        repo=repo,
        branch=branch,
        token=token,
        timeout=timeout,
    )
    return mappings


def github_put_json_with_retry(
    repo: str,
    branch: str,
    file_path: str,
    token: str,
    build_content_fn: Callable[[Any], Any],
    commit_message: str,
    *,
    max_retries: int = 3,
    timeout: int = GITHUB_API_TIMEOUT,
) -> tuple[bool, str | None]:
    """Fetch-modify-PUT a JSON file via GitHub Contents API with 409 Conflict retry."""
    url = f"https://api.github.com/repos/{repo}/contents/{file_path}"
    headers = _github_headers(token)

    last_error: str | None = None
    for attempt in range(max_retries):
        try:
            sha: str | None = None
            existing_obj: Any = None

            get_res = requests.get(
                url,
                headers=headers,
                params={"ref": branch},
                timeout=timeout,
            )
            if get_res.status_code == 200:
                data = get_res.json()
                sha = data.get("sha")
                content_b64 = data.get("content")
                if content_b64:
                    try:
                        decoded = base64.b64decode(content_b64).decode("utf-8")
                        existing_obj = json.loads(decoded)
                    except Exception:
                        existing_obj = None
            elif get_res.status_code != 404:
                msg = _extract_github_error_message(get_res)
                return False, f"GitHub API Error ({get_res.status_code}): {msg}"

            updated_obj = build_content_fn(existing_obj)
            content_str = json.dumps(updated_obj, indent=4)
            new_content_b64 = base64.b64encode(content_str.encode("utf-8")).decode("utf-8")

            payload: dict[str, Any] = {
                "message": commit_message,
                "content": new_content_b64,
                "branch": branch,
            }
            if sha:
                payload["sha"] = sha

            put_res = requests.put(url, headers=headers, json=payload, timeout=timeout)
            if put_res.status_code in (200, 201):
                return True, None

            msg = _extract_github_error_message(put_res)
            last_error = f"GitHub API Error ({put_res.status_code}): {msg}"
            if put_res.status_code == 409 and attempt < max_retries - 1:
                continue
            return False, last_error
        except Exception as exc:
            return False, str(exc)

    return False, last_error or "GitHub API Error: max retries exceeded"


def sync_pr_mappings_to_github(
    mappings: dict[str, dict[str, str]],
    repo: str,
    branch: str,
    token: str,
    *,
    file_path: str = "pr_mappings.json",
    max_retries: int = 3,
    timeout: int = GITHUB_API_TIMEOUT,
) -> tuple[bool, str | None]:
    """Persist pr_mappings.json to GitHub with timeout and 409 retry."""
    return github_put_json_with_retry(
        repo=repo,
        branch=branch,
        file_path=file_path,
        token=token,
        build_content_fn=lambda _existing: mappings,
        commit_message="Update pr_mappings.json via NetSuite App UI",
        max_retries=max_retries,
        timeout=timeout,
    )


def save_pr_mappings(
    mappings: dict[str, dict[str, str]],
    *,
    local_path: Path | str,
    repo: str | None = None,
    branch: str = "main",
    token: str | None = None,
) -> tuple[bool, str | None]:
    """Write pr_mappings.json locally (best-effort) and sync to GitHub if configured."""
    try:
        path = Path(local_path)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(mappings, fh, indent=4)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        pass

    if not token or not repo:
        return True, None

    return sync_pr_mappings_to_github(
        mappings=mappings,
        repo=repo,
        branch=branch,
        token=token,
    )


def sync_audit_log_to_github(
    new_entry: dict[str, Any],
    repo: str,
    branch: str,
    token: str,
    *,
    file_path: str = "audit_log.json",
    max_entries: int = AUDIT_LOG_MAX_ENTRIES,
    max_retries: int = 3,
    timeout: int = GITHUB_API_TIMEOUT,
) -> tuple[bool, str | None]:
    """Prepend an entry to audit_log.json on GitHub, capped at max_entries, with 409 retry."""

    def _build_log(existing: Any) -> list[dict[str, Any]]:
        current_log = list(existing) if isinstance(existing, list) else []
        current_log.insert(0, new_entry)
        return current_log[:max_entries]

    return github_put_json_with_retry(
        repo=repo,
        branch=branch,
        file_path=file_path,
        token=token,
        build_content_fn=_build_log,
        commit_message="Audit Log Entry: Processed order via NetSuite App",
        max_retries=max_retries,
        timeout=timeout,
    )
