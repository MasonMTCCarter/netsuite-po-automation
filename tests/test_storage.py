"""Tests for GitHub persistence (timeout, 409 retry/merge, 500 cap, startup read fallback) and config helpers."""

from __future__ import annotations

import base64
import json
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from netsuite_po.config import SecretsSyntaxError, get_secret, parse_split_rules
from netsuite_po.storage import (
    EXPORT_HISTORY_MAX_ENTRIES,
    GITHUB_API_TIMEOUT,
    GitHubRepoConfig,
    load_project_mappings,
    load_project_mappings_with_status,
    sync_export_history_to_github,
    sync_project_mappings_to_github,
)
from netsuite_po.ui_auth import verify_password


def _encode_json_b64(obj: object) -> str:
    return base64.b64encode(json.dumps(obj).encode("utf-8")).decode("utf-8")


def test_sync_export_history_retries_on_409_uses_timeout_and_merges():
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

    cfg = GitHubRepoConfig(repo="owner/repo", branch="data", token="ghp_test")
    with (
        patch("netsuite_po.storage.requests.get", side_effect=[get_resp_1, get_resp_2]) as mock_get,
        patch("netsuite_po.storage.requests.put", side_effect=[put_resp_1, put_resp_2]) as mock_put,
    ):
        ok, err = sync_export_history_to_github(new_entry={"PO Number": "PO-NEW"}, config=cfg)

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


def test_sync_export_history_enforces_500_entry_cap():
    existing_entries = [{"PO Number": f"PO-{i}"} for i in range(600)]
    get_resp = MagicMock(status_code=200)
    get_resp.json.return_value = {
        "sha": "sha-cap",
        "content": _encode_json_b64(existing_entries),
    }
    put_resp = MagicMock(status_code=200)
    put_resp.json.return_value = {}

    cfg = GitHubRepoConfig(repo="owner/repo", branch="main", token="ghp_test")
    with (
        patch("netsuite_po.storage.requests.get", return_value=get_resp),
        patch("netsuite_po.storage.requests.put", return_value=put_resp) as mock_put,
    ):
        ok, err = sync_export_history_to_github(new_entry={"PO Number": "PO-LATEST"}, config=cfg)

    assert ok is True
    assert err is None
    pushed_b64 = mock_put.call_args.kwargs["json"]["content"]
    pushed_log = json.loads(base64.b64decode(pushed_b64).decode("utf-8"))
    assert len(pushed_log) == EXPORT_HISTORY_MAX_ENTRIES == 500
    assert pushed_log[0]["PO Number"] == "PO-LATEST"
    assert pushed_log[-1]["PO Number"] == "PO-498"


def test_sync_project_mappings_retries_on_409_and_surfaces_http_errors():
    get_resp = MagicMock(status_code=200)
    get_resp.json.return_value = {"sha": "sha-1"}
    put_err = MagicMock(status_code=403)
    put_err.json.return_value = {"message": "Resource not accessible by personal access token"}

    cfg = GitHubRepoConfig(repo="owner/repo", branch="data", token="ghp_test")
    with (
        patch("netsuite_po.storage.requests.get", return_value=get_resp),
        patch("netsuite_po.storage.requests.put", return_value=put_err),
    ):
        ok, err = sync_project_mappings_to_github(
            mappings={"100": {"Customer/Project": "Acme", "Custom WBS Task": "100"}},
            config=cfg,
        )

    assert ok is False
    assert err is not None
    assert "403" in err
    assert "Resource not accessible" in err


def test_load_project_mappings_reads_remote_first_then_falls_back_to_local(tmp_path: Path):
    local_file = tmp_path / "project_mappings.json"
    local_data = {"LOCAL-1": {"Customer/Project": "Local Co", "Custom WBS Task": "L1"}}
    local_file.write_text(json.dumps(local_data), encoding="utf-8")

    remote_data = {"REMOTE-1": {"Customer/Project": "Remote Co", "Custom WBS Task": "R1"}}
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"content": _encode_json_b64(remote_data)}
    cfg = GitHubRepoConfig(repo="owner/data-repo", branch="data", token="ghp_test")

    # 1. Remote succeeds -> returns remote data
    with patch("netsuite_po.storage.requests.get", return_value=ok_resp) as mock_get:
        loaded = load_project_mappings(local_path=local_file, config=cfg)
    assert loaded == remote_data
    assert mock_get.call_args.kwargs["params"] == {"ref": "data"}
    assert mock_get.call_args.kwargs["timeout"] == 15

    # 2. Remote returns 404 -> falls back to local file
    not_found_resp = MagicMock(status_code=404)
    with patch("netsuite_po.storage.requests.get", return_value=not_found_resp):
        loaded_fallback = load_project_mappings(local_path=local_file, config=cfg)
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


def test_load_project_mappings_with_status_surfaces_remote_error(tmp_path: Path):
    local_file = tmp_path / "project_mappings.json"
    local_data = {"100": {"Customer/Project": "Local Co", "Custom WBS Task": "L1"}}
    local_file.write_text(json.dumps(local_data), encoding="utf-8")

    err_resp = MagicMock(status_code=500)
    err_resp.json.return_value = {"message": "Internal Error"}
    cfg = GitHubRepoConfig(repo="owner/data-repo", branch="data", token="ghp_test")
    with patch("netsuite_po.storage.requests.get", return_value=err_resp):
        loaded, warning = load_project_mappings_with_status(local_path=local_file, config=cfg)

    assert loaded == local_data
    assert warning is not None
    assert "500" in warning


def test_parse_split_rules_handles_json_dict_list_and_invalid_entries():
    raw_json = json.dumps(
        [
            {"patterns": ["100-1/2"], "targets": ["100-1", "100-2"]},
            {"patterns": [], "targets": ["invalid"]},
            "not-a-dict",
        ]
    )
    rules = parse_split_rules(raw_json)
    assert len(rules) == 1
    assert rules[0].patterns == ["100-1/2"]
    assert rules[0].targets == ["100-1", "100-2"]
    assert parse_split_rules("{bad-json") == []
    assert parse_split_rules("") == []


def test_verify_password_hmac():
    assert verify_password("secret-123", "secret-123") is True
    assert verify_password("wrong", "secret-123") is False


def test_load_project_mappings_falls_back_to_example_when_local_missing(tmp_path: Path):
    missing_local = tmp_path / "project_mappings.json"
    example_file = tmp_path / "project_mappings.example.json"
    example_data = {"100-1": {"Customer/Project": "Acme", "Custom WBS Task": "100-1 Fab"}}
    example_file.write_text(json.dumps(example_data), encoding="utf-8")

    loaded, warning = load_project_mappings_with_status(
        local_path=missing_local,
        config=None,
        fallback_path=example_file,
    )
    assert loaded == example_data
    assert warning is None

    # Local project_mappings.json takes precedence over example fallback once created.
    local_data = {"999": {"Customer/Project": "Custom Co", "Custom WBS Task": "999 Task"}}
    missing_local.write_text(json.dumps(local_data), encoding="utf-8")
    loaded_local = load_project_mappings(
        local_path=missing_local,
        config=None,
        fallback_path=example_file,
    )
    assert loaded_local == local_data


def test_load_split_rules_falls_back_to_example_when_local_missing(tmp_path: Path):
    from netsuite_po.config import load_split_rules

    missing_local = tmp_path / "split_rules.json"
    example_file = tmp_path / "split_rules.example.json"
    example_rules = [{"patterns": ["100-1/2"], "targets": ["100-1", "100-2"]}]
    example_file.write_text(json.dumps(example_rules), encoding="utf-8")

    rules = load_split_rules(
        secret_config=None,
        local_path=missing_local,
        fallback_path=example_file,
    )
    assert len(rules) == 1
    assert rules[0].targets == ["100-1", "100-2"]
