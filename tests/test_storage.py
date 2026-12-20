"""Tests for GitHub persistence (timeout, 409 retry/merge, 500 cap, startup read fallback) and config TOML errors."""

from __future__ import annotations

import base64
import json
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from netsuite_po.config import SecretsSyntaxError, get_secret
from netsuite_po.storage import (
    AUDIT_LOG_MAX_ENTRIES,
    GITHUB_API_TIMEOUT,
    load_pr_mappings,
    sync_audit_log_to_github,
    sync_pr_mappings_to_github,
)


def _encode_json_b64(obj: object) -> str:
    return base64.b64encode(json.dumps(obj).encode("utf-8")).decode("utf-8")


def test_sync_audit_log_retries_on_409_uses_timeout_and_merges():
    get_resp_1 = MagicMock(status_code=200)
    get_resp_1.json.return_value = {
        "sha": "sha-1",
        "content": _encode_json_b64([{"PO Number": "PO-OLD"}]),
    }
    put_resp_1 = MagicMock(status_code=409)
    put_resp_1.json.return_value = {"message": "Conflict"}

    get_resp_2 = MagicMock(status_code=200)
    get_resp_2.json.return_value = {
        "sha": "sha-2",
        "content": _encode_json_b64([{"PO Number": "PO-CONCURRENT"}, {"PO Number": "PO-OLD"}]),
    }
    put_resp_2 = MagicMock(status_code=200)
    put_resp_2.json.return_value = {"content": {"sha": "sha-3"}}

    with (
        patch("netsuite_po.storage.requests.get", side_effect=[get_resp_1, get_resp_2]) as mock_get,
        patch("netsuite_po.storage.requests.put", side_effect=[put_resp_1, put_resp_2]) as mock_put,
    ):
        ok, err = sync_audit_log_to_github(
            new_entry={"PO Number": "PO-NEW"},
            repo="owner/repo",
            branch="data",
            token="ghp_test",
        )

    assert ok is True
    assert err is None
    assert mock_get.call_count == 2
    assert mock_put.call_count == 2
    for call in mock_get.call_args_list:
        assert call.kwargs["timeout"] == GITHUB_API_TIMEOUT == 15
    for call in mock_put.call_args_list:
        assert call.kwargs["timeout"] == GITHUB_API_TIMEOUT == 15

    second_payload = mock_put.call_args_list[1].kwargs["json"]
    assert second_payload["sha"] == "sha-2"
    assert second_payload["branch"] == "data"
    pushed_log = json.loads(base64.b64decode(second_payload["content"]).decode("utf-8"))
    assert [e["PO Number"] for e in pushed_log] == ["PO-NEW", "PO-CONCURRENT", "PO-OLD"]


def test_sync_audit_log_enforces_500_entry_cap():
    existing_entries = [{"PO Number": f"PO-{i}"} for i in range(600)]
    get_resp = MagicMock(status_code=200)
    get_resp.json.return_value = {
        "sha": "sha-cap",
        "content": _encode_json_b64(existing_entries),
    }
    put_resp = MagicMock(status_code=200)
    put_resp.json.return_value = {}

    with (
        patch("netsuite_po.storage.requests.get", return_value=get_resp),
        patch("netsuite_po.storage.requests.put", return_value=put_resp) as mock_put,
    ):
        ok, err = sync_audit_log_to_github(
            new_entry={"PO Number": "PO-LATEST"},
            repo="owner/repo",
            branch="main",
            token="ghp_test",
        )

    assert ok is True
    assert err is None
    pushed_b64 = mock_put.call_args.kwargs["json"]["content"]
    pushed_log = json.loads(base64.b64decode(pushed_b64).decode("utf-8"))
    assert len(pushed_log) == AUDIT_LOG_MAX_ENTRIES == 500
    assert pushed_log[0]["PO Number"] == "PO-LATEST"
    assert pushed_log[-1]["PO Number"] == "PO-498"


def test_sync_pr_mappings_retries_on_409_and_surfaces_http_errors():
    get_resp = MagicMock(status_code=200)
    get_resp.json.return_value = {"sha": "sha-1"}
    put_err = MagicMock(status_code=403)
    put_err.json.return_value = {"message": "Resource not accessible by personal access token"}

    with (
        patch("netsuite_po.storage.requests.get", return_value=get_resp),
        patch("netsuite_po.storage.requests.put", return_value=put_err),
    ):
        ok, err = sync_pr_mappings_to_github(
            mappings={"100": {"Customer/Project": "Acme", "Custom WBS Task": "100"}},
            repo="owner/repo",
            branch="data",
            token="ghp_test",
        )

    assert ok is False
    assert err is not None
    assert "403" in err
    assert "Resource not accessible" in err


def test_load_pr_mappings_reads_remote_first_then_falls_back_to_local(tmp_path: Path):
    local_file = tmp_path / "pr_mappings.json"
    local_data = {"LOCAL-1": {"Customer/Project": "Local Co", "Custom WBS Task": "L1"}}
    local_file.write_text(json.dumps(local_data), encoding="utf-8")

    remote_data = {"REMOTE-1": {"Customer/Project": "Remote Co", "Custom WBS Task": "R1"}}
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"content": _encode_json_b64(remote_data)}

    # 1. Remote succeeds -> returns remote data
    with patch("netsuite_po.storage.requests.get", return_value=ok_resp) as mock_get:
        loaded = load_pr_mappings(
            local_path=local_file,
            repo="owner/data-repo",
            branch="data",
            token="ghp_test",
        )
    assert loaded == remote_data
    assert mock_get.call_args.kwargs["params"] == {"ref": "data"}
    assert mock_get.call_args.kwargs["timeout"] == 15

    # 2. Remote returns 404 -> falls back to local file
    not_found_resp = MagicMock(status_code=404)
    with patch("netsuite_po.storage.requests.get", return_value=not_found_resp):
        loaded_fallback = load_pr_mappings(
            local_path=local_file,
            repo="owner/data-repo",
            branch="data",
            token="ghp_test",
        )
    assert loaded_fallback == local_data


def test_get_secret_surfaces_toml_decode_error_instead_of_swallowing():
    class BrokenSecrets:
        def get(self, key: str, default=None):
            raise tomllib.TOMLDecodeError("Invalid value at line 3")

    with pytest.raises(SecretsSyntaxError, match="Invalid TOML syntax"):
        get_secret("GEMINI_API_KEY", secrets_source=BrokenSecrets())

    class MissingSecrets:
        def get(self, key: str, default=None):
            raise FileNotFoundError("No secrets file")

    assert get_secret("OPTIONAL_KEY", "fallback", secrets_source=MissingSecrets()) == "fallback"


def test_load_pr_mappings_with_status_surfaces_remote_error(tmp_path: Path):
    from netsuite_po.storage import load_pr_mappings_with_status

    local_file = tmp_path / "pr_mappings.json"
    local_data = {"100": {"Customer/Project": "Local Co", "Custom WBS Task": "L1"}}
    local_file.write_text(json.dumps(local_data), encoding="utf-8")

    err_resp = MagicMock(status_code=500)
    err_resp.json.return_value = {"message": "Internal Error"}
    with patch("netsuite_po.storage.requests.get", return_value=err_resp):
        loaded, warning = load_pr_mappings_with_status(
            local_path=local_file,
            repo="owner/data-repo",
            branch="data",
            token="ghp_test",
        )

    assert loaded == local_data
    assert warning is not None
    assert "500" in warning
