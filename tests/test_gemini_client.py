"""Tests for unified google-genai client structured output and fallback on 429, 503, and 404."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types

from netsuite_po.gemini_client import (
    DEFAULT_MODEL_CHAIN,
    QUICK_EDIT_MODEL_CHAIN,
    GeminiClient,
    GeminiFallbackExhaustedError,
)
from netsuite_po.schemas import OrderOutput, QuickEditCommand


class FakeAPIError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"{code} {message}")
        self.code = code


def _make_mock_client(side_effect):
    mock_models = MagicMock()
    mock_models.generate_content.side_effect = side_effect
    return SimpleNamespace(models=mock_models)


def test_extract_order_structured_output_and_fallback_on_429_and_503():
    valid_payload = {
        "shipping_cost": 15.5,
        "items": [
            {
                "Line Item": "1",
                "PO": "PO500",
                "PR #": "100-1",
                "Manufacturer Part Number": "MPN-A",
                "Item Description": "Sensor",
                "Qty": 2,
                "Cost Price": 50.0,
                "Amount": 100.0,
                "Confidence Score": 0.98,
            }
        ],
    }
    ok_response = SimpleNamespace(parsed=None, text=json.dumps(valid_payload))

    fake_sdk_client = _make_mock_client(
        [
            FakeAPIError(429, "ResourceExhausted"),
            FakeAPIError(503, "ServiceUnavailable"),
            ok_response,
        ]
    )
    client = GeminiClient(
        api_key="test-key",
        client=fake_sdk_client,
        retry_attempts=1,
        retry_wait_min=0.0,
        retry_wait_max=0.0,
    )

    order, model_used, raw = client.extract_order("Extract this order", text_content="Order Info")

    assert isinstance(order, OrderOutput)
    assert model_used == DEFAULT_MODEL_CHAIN[2]
    assert order.shipping_cost == 15.5
    assert len(order.items) == 1
    assert order.items[0].model_dump(by_alias=True)["Manufacturer Part Number"] == "MPN-A"
    assert raw["shipping_cost"] == 15.5

    called_models = [
        call.kwargs["model"] for call in fake_sdk_client.models.generate_content.call_args_list
    ]
    assert called_models == list(DEFAULT_MODEL_CHAIN[:3])


def test_parse_quick_edit_falls_back_on_404_model_not_found():
    cmd_obj = QuickEditCommand(
        target_column="Qty",
        filter_column="Item Description",
        search_keyword="Widget",
        new_value="5",
        exact_match=False,
    )
    ok_response = SimpleNamespace(parsed=cmd_obj, text=cmd_obj.model_dump_json())

    fake_sdk_client = _make_mock_client(
        [
            FakeAPIError(404, "Model not found"),
            ok_response,
        ]
    )
    client = GeminiClient(
        api_key="test-key",
        client=fake_sdk_client,
        retry_attempts=2,
        retry_wait_min=0.0,
        retry_wait_max=0.0,
    )

    cmd, model_used = client.parse_quick_edit(
        "Change Qty to 5 for Widget",
        ["Line Item", "Item Description", "Qty", "Cost Price"],
    )

    assert isinstance(cmd, QuickEditCommand)
    assert cmd.target_column == "Qty"
    assert cmd.new_value == "5"
    assert model_used == QUICK_EDIT_MODEL_CHAIN[1]
    called_models = [
        call.kwargs["model"] for call in fake_sdk_client.models.generate_content.call_args_list
    ]
    assert called_models == list(QUICK_EDIT_MODEL_CHAIN[:2])
    # 404 should fall back immediately without wasting retries on model 0
    assert fake_sdk_client.models.generate_content.call_count == 2


def test_fallback_exhausted_raises_clear_error():
    errors = [
        FakeAPIError(429, "Quota exceeded"),
        TimeoutError("Request timed out"),
        FakeAPIError(503, "Service unavailable"),
        FakeAPIError(404, "Model not found"),
        FakeAPIError(429, "Quota exceeded"),
    ]
    fake_sdk_client = _make_mock_client(errors[: len(DEFAULT_MODEL_CHAIN)])
    client = GeminiClient(
        api_key="test-key",
        client=fake_sdk_client,
        retry_attempts=1,
        retry_wait_min=0.0,
        retry_wait_max=0.0,
    )

    with pytest.raises(GeminiFallbackExhaustedError, match="All fallback models exhausted"):
        client.extract_order("Extract order", file_bytes=b"%PDF-1.4", mime_type="application/pdf")


def test_extract_order_falls_back_on_max_tokens_truncation_and_500():
    valid_payload = {
        "shipping_cost": 0.0,
        "items": [
            {
                "Line Item": "1",
                "PO": "PO900",
                "PR #": "100",
                "Manufacturer Part Number": "MPN-TRUNC",
                "Item Description": "Large Order Item",
                "Qty": 1,
                "Cost Price": 10.0,
                "Amount": 10.0,
                "Confidence Score": 0.99,
            }
        ],
    }
    truncated_response = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
        parsed=None,
        text=None,
    )
    ok_response = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason="STOP")],
        parsed=None,
        text=json.dumps(valid_payload),
    )

    fake_sdk_client = _make_mock_client(
        [
            truncated_response,
            FakeAPIError(500, "Internal Server Error"),
            ok_response,
        ]
    )
    client = GeminiClient(
        api_key="test-key",
        client=fake_sdk_client,
        retry_attempts=1,
        retry_wait_min=0.0,
        retry_wait_max=0.0,
    )

    order, model_used, _raw = client.extract_order("Extract large order", text_content="...")

    assert model_used == DEFAULT_MODEL_CHAIN[2]
    assert len(order.items) == 1
    assert len(client.last_fallback_notes) == 2
    assert "MAX_TOKENS" in client.last_fallback_notes[0]
    assert "500" in client.last_fallback_notes[1]


def test_default_client_passes_http_timeout_options():
    with patch("netsuite_po.gemini_client.genai.Client") as mock_client_cls:
        GeminiClient(api_key="test")

    mock_client_cls.assert_called_once_with(
        api_key="test",
        http_options=types.HttpOptions(timeout=30_000),
    )
