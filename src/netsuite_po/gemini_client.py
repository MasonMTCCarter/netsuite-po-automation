"""Unified google-genai client with tenacity retries and multi-model fallback."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from netsuite_po.schemas import OrderOutput, QuickEditCommand

DEFAULT_MODEL_CHAIN: tuple[str, ...] = (
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)

QUICK_EDIT_MODEL_CHAIN: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-helium",
)

T = TypeVar("T", bound=BaseModel)


class GeminiFallbackExhaustedError(RuntimeError):
    """Raised when every model in the fallback chain fails with a fallback-eligible error."""


class GeminiTruncatedOutputError(RuntimeError):
    """Raised when Gemini stops due to MAX_TOKENS or returns a truncated/empty structured body."""


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def is_timeout_error(exc: BaseException) -> bool:
    """Return True if exc represents a network or request timeout."""
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    if "timeout" in name or "connectionerror" in name:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("timed out", "timeout", "deadline exceeded", "504"))


def is_transient_retry_error(exc: BaseException) -> bool:
    """Return True for transient errors worth retrying on the same model (429, 500, 502, 503, timeouts)."""
    code = _extract_status_code(exc)
    if code in (429, 500, 502, 503):
        return True
    if is_timeout_error(exc):
        return True
    name = type(exc).__name__.lower()
    if any(
        tok in name
        for tok in ("resourceexhausted", "ratelimit", "serviceunavailable", "internalservererror")
    ):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "500",
            "502",
            "503",
            "quota",
            "rate limit",
            "resourceexhausted",
            "resource_exhausted",
            "serviceunavailable",
            "service unavailable",
            "unavailable",
            "internal server error",
            "bad gateway",
        )
    )


def is_fallback_error(exc: BaseException) -> bool:
    """Return True when the client should fall back to the next model (429, 5xx, 404, timeouts, truncation)."""
    if isinstance(exc, GeminiTruncatedOutputError):
        return True
    if is_transient_retry_error(exc):
        return True
    code = _extract_status_code(exc)
    if code == 404:
        return True
    name = type(exc).__name__.lower()
    if "notfound" in name:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("404", "not found", "not_found", "model not found"))


def build_extraction_prompt(
    *,
    po_number: str = "",
    custom_instructions: str = "",
    company_name: str = "",
) -> str:
    """Build the system/user prompt for NetSuite purchase order extraction."""
    instructions_list = [
        "Exclude any freight, shipping, tax, handling, or non-item charge lines from the line items list.",
        "Ensure Manufacturer Part Number is used (NOT vendor part numbers).",
        "Exclude 'Form' and 'Vendor' columns.",
    ]
    if custom_instructions.strip():
        instructions_list.append(custom_instructions.strip())

    full_custom_instructions = "\n".join(f"- {inst}" for inst in instructions_list)
    po_instruction = (
        f"- PO Number to use for all items: {po_number.strip()}"
        if po_number.strip()
        else "- PO Number: Leave blank unless explicitly found in the document."
    )
    company_example = f' (e.g., "{company_name.strip()}")' if company_name.strip() else ""

    return f"""
You are a data extraction assistant for NetSuite imports.
Extract line items and shipping cost from the provided document/text and output structured data.

Context & Rules:
{po_instruction}
- Custom Instructions:
{full_custom_instructions}

CRITICAL EXTRACTION RULES:
1. TABLE EXCLUSIONS: Always exclude tax, freight, shipping, and handling charge lines from the line items array.
2. SHIPPING EXTRACTION: Extract the separate shipping/freight cost amount (if present) as a float into "shipping_cost". If no shipping cost is present, set "shipping_cost" to null.
3. PR # VERBATIM PRESERVATION & NO GUESSING:
   - Extract and retain the FULL string present in the PR / Job / Order reference line word-for-word.
   - DO NOT strip out or discard job names, room descriptions, notes, numbers, or prefixes/suffixes.
   - NEVER infer, guess, or reverse-engineer a PR # based on the Company Name{company_example} or the mapping rules. If no explicit Job, Quote, or PR number is written on the line items or header for a project, you MUST leave the PR # field empty.
4. MATH EVALUATION RULE: ONLY if the 'Qty', 'Cost Price', or 'Amount' fields contain a mathematical expression (e.g., `=10+20`), evaluate it and output the calculated numerical value. DO NOT evaluate math expressions if they appear in 'Manufacturer Part Number', 'Item Description', or any other text fields.
5. CONFIDENCE SCORING: Evaluate how certain you are of the extraction for each row. Provide a "Confidence Score" between 0.0 and 1.0. Assign a score below 0.8 if the item data was difficult to parse, blurry, ambiguous, or required guesswork.
6. EXHAUSTIVE EXTRACTION: You MUST process and extract every single valid line item from the provided text. Do not stop early, do not skip lines, and do not summarize. You must continue extracting items until the very end of the provided order text.
7. CONSOLIDATE SPLIT SHIPMENTS: If the exact same item appears multiple times because it was split into multiple shipments at different times (e.g., identical 'Line Item' number and 'Manufacturer Part Number' with matching 'Cost Price' and 'PR #'), combine them into a single line item and sum their 'Qty' and 'Amount'.
""".strip()


def build_quick_edit_prompt(edit_prompt: str, available_columns: Sequence[str]) -> str:
    """Build the prompt for converting a natural-language edit into a QuickEditCommand."""
    cols_context = ", ".join(available_columns)
    return f"""
Convert the user's table editing request into a structured JSON command.
Available Columns: {cols_context}
User Request: "{edit_prompt}"

Rules:
- Use 'ALL' for search_keyword if the change applies to the entire table.
- target_column and filter_column MUST match the exact column names available.
- new_value should be the string representation of what needs to be inserted.
- MAPPING OVERRIDE: If the user asks to change the Job, Project, or WBS to a known numerical/alphanumeric code (like 100-1, 200-2, 1000, etc.), you MUST set the `target_column` to 'PR #'. The backend system will automatically derive the Customer/Project and WBS from the PR #.
""".strip()


class GeminiClient:
    """Unified google-genai wrapper supporting structured Pydantic output and model fallback."""

    def __init__(
        self,
        api_key: str,
        *,
        models: Sequence[str] = DEFAULT_MODEL_CHAIN,
        quick_edit_models: Sequence[str] = QUICK_EDIT_MODEL_CHAIN,
        client: Any | None = None,
        retry_attempts: int = 3,
        retry_wait_min: float = 2.0,
        retry_wait_max: float = 10.0,
        timeout_ms: int = 30_000,
    ) -> None:
        self._client = (
            client
            if client is not None
            else genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        )
        self.models: tuple[str, ...] = tuple(models)
        self.quick_edit_models: tuple[str, ...] = tuple(quick_edit_models)
        if not self.models or not self.quick_edit_models:
            raise ValueError("At least one Gemini model must be configured.")
        self.retry_attempts = retry_attempts
        self.retry_wait_min = retry_wait_min
        self.retry_wait_max = retry_wait_max
        self.last_fallback_notes: list[str] = []

    def _call_model_with_retry(
        self,
        model_name: str,
        contents: Any,
        config: types.GenerateContentConfig,
    ) -> Any:
        retrying = Retrying(
            stop=stop_after_attempt(self.retry_attempts),
            wait=wait_exponential(
                multiplier=1,
                min=self.retry_wait_min,
                max=self.retry_wait_max,
            ),
            retry=retry_if_exception(is_transient_retry_error),
            reraise=True,
        )
        for attempt in retrying:
            with attempt:
                return self._client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
        raise RuntimeError("Retry loop exited unexpectedly.")  # pragma: no cover

    def _try_model(
        self,
        model_name: str,
        contents: Any,
        config: types.GenerateContentConfig,
        response_schema: type[T],
    ) -> tuple[T, str, dict[str, Any]]:
        response = self._call_model_with_retry(model_name, contents, config)
        parsed_obj, raw_dict = self._parse_response(response, response_schema)
        return parsed_obj, model_name, raw_dict

    def generate_structured(
        self,
        contents: Any,
        response_schema: type[T],
        *,
        temperature: float = 0.1,
        models: Sequence[str] | None = None,
    ) -> tuple[T, str, dict[str, Any]]:
        """Call Gemini with structured JSON output and automatic multi-model fallback."""
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        active_models = tuple(models) if models is not None else self.models
        self.last_fallback_notes = []
        last_error: Exception | None = None
        for model_name in active_models:
            try:
                return self._try_model(model_name, contents, config, response_schema)
            except Exception as exc:
                if not is_fallback_error(exc):
                    raise
                last_error = exc
                self.last_fallback_notes.append(f"{model_name}: {exc}")

        raise GeminiFallbackExhaustedError(
            f"All fallback models exhausted ({', '.join(active_models)}). "
            f"Last error: {last_error}"
        ) from last_error

    @staticmethod
    def _check_finish_reason(response: Any) -> None:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return
        finish_reason = getattr(candidates[0], "finish_reason", None)
        if finish_reason is None:
            return
        reason_str = str(getattr(finish_reason, "name", finish_reason)).upper()
        if "MAX_TOKENS" in reason_str:
            raise GeminiTruncatedOutputError(
                "Gemini output was truncated (finish_reason=MAX_TOKENS)."
            )

    @staticmethod
    def _parse_response(response: Any, response_schema: type[T]) -> tuple[T, dict[str, Any]]:
        GeminiClient._check_finish_reason(response)

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed, parsed.model_dump(by_alias=True)

        text = getattr(response, "text", None)
        if not text:
            raise GeminiTruncatedOutputError(
                "Gemini returned an empty response body (possible output truncation)."
            )
        raw_dict = json.loads(text)
        validated = response_schema.model_validate(raw_dict)
        return validated, raw_dict

    def extract_order(
        self,
        prompt: str,
        *,
        text_content: str | None = None,
        file_bytes: bytes | None = None,
        mime_type: str | None = None,
    ) -> tuple[OrderOutput, str, dict[str, Any]]:
        """Extract structured OrderOutput from text or binary PDF/image content."""
        if file_bytes is not None and mime_type is not None:
            contents: list[Any] = [
                prompt,
                types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            ]
        elif text_content is not None:
            contents = [f"{prompt}\n\n{text_content}"]
        else:
            contents = [prompt]

        return self.generate_structured(contents, OrderOutput, temperature=0.1)

    def parse_quick_edit(
        self,
        edit_prompt: str,
        available_columns: Sequence[str],
    ) -> tuple[QuickEditCommand, str]:
        """Parse a natural-language table edit command via the Flash-first fallback chain."""
        prompt = build_quick_edit_prompt(edit_prompt, available_columns)
        cmd, model_used, _raw = self.generate_structured(
            [prompt],
            QuickEditCommand,
            temperature=0.0,
            models=self.quick_edit_models,
        )
        return cmd, model_used
