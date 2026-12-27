"""Issue #2: Offline counterfactual PR# guardrail simulation & E-vs-B failure forensics."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from benchmarks.analysis.loader import (
    _coerce_finite_float,
    normalize_prediction_payload,
)
from benchmarks.analysis.metrics import (
    ContenderEvaluation,
    QuoteScore,
    _evaluate_edge_case_flags,
    _score_single_items,
)
from benchmarks.analysis.stats import _micro_f1_vec, exact_mcnemar, wilson_ci
from benchmarks.evaluate import _ITEM_FIELDS, _align_items, _f1_score, _norm_str, _safe_div
from netsuite_po.schemas import _strip_currency

GroundingMode = Literal["strict", "alnum_norm", "token_all"]
GROUNDING_MODES: tuple[GroundingMode, ...] = ("strict", "alnum_norm", "token_all")
CANONICAL_GROUNDING_MODE: GroundingMode = "alnum_norm"

TIER_S_BENCHMARK_KEYS: tuple[str, ...] = (
    "tier_s_500:E",
    "tier_s_500:B",
    "tier_s_500:F2",
    "tier_s_500:G3_s500",
    "tier_s_500:G5_s500",
)

FLAG_NAMES: tuple[str, ...] = (
    "parse_failure",
    "empty_items",
    "blank_mpn",
    "math_mismatch",
    "post_hybrid_repaired",
    "pr_ungrounded",
)

TAXONOMY_BUCKETS: tuple[str, ...] = (
    "blank_omitted",
    "vendor_sku_or_wrong_column",
    "truncation_or_affix_drift",
    "format_or_char_mutation",
    "hallucinated_or_synthetic_drift",
    "item_count_or_alignment_drop",
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_MATH_TOL = 0.02


@dataclass(frozen=True)
class SourceDocument:
    """Extracted source document text plus provenance status."""

    text: str
    status: Literal["native_text", "ocr_fallback", "unverifiable_scan", "empty_source"]


@dataclass(frozen=True)
class QuoteGuardrailFlags:
    """Deterministic per-quote guardrail flags reused by cascade routing simulation."""

    quote_id: str
    flags: dict[str, bool]
    pr_ungrounded_by_mode: dict[str, bool]
    source_status: str
    min_confidence: float
    missing_confidence_items: int
    parse_failure: bool

    @property
    def any_flag(self) -> bool:
        return any(self.flags.values())


def _normalize_alnum(text: str) -> str:
    return _NON_ALNUM_RE.sub("", text.lower())


def _extract_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _load_ocr_cache(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    cache: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            qid = rec.get("quote_id")
            if qid:
                cache[str(qid)] = str(rec.get("markdown", ""))
    return cache


def _extract_pdf_text_local(path: Path) -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        proc = subprocess.run(
            [pdftotext, str(path), "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception:
        return ""


def _extract_spreadsheet_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        try:
            import openpyxl

            wb = openpyxl.load_workbook(path, data_only=False)
            lines: list[str] = []
            for sheet in wb.worksheets:
                for row in sheet.iter_rows(values_only=True):
                    vals = ["" if v is None else str(v) for v in row]
                    if any(v.strip() for v in vals):
                        lines.append("\t".join(vals))
            return "\n".join(lines)
        except Exception:
            return ""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if "<table" not in raw.lower():
        return raw
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw, "lxml")
        return soup.get_text(" ", strip=True)
    except Exception:
        return raw


def _extract_native_text(path: Path, archetype: str) -> str:
    if not path.exists():
        return ""
    suffix = path.suffix.lower()
    if archetype == "email_txt" or suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".xlsx", ".xls", ".html", ".htm"}:
        return _extract_spreadsheet_text(path)
    if suffix == ".pdf":
        return _extract_pdf_text_local(path)
    return ""


def load_source_texts(
    manifest_records: list[dict[str, Any]],
    data_dir: Path,
    ocr_cache_path: Path | None = None,
) -> dict[str, SourceDocument]:
    """Load source text per quote, using OCR fallback for scans and tagging empty scans."""
    ocr_cache = _load_ocr_cache(ocr_cache_path)
    docs: dict[str, SourceDocument] = {}

    for rec in manifest_records:
        qid = str(rec["quote_id"])
        archetype = str(rec.get("archetype", ""))
        ocr_text = ocr_cache.get(qid, "")
        if archetype == "scanned_pdf":
            if ocr_text.strip():
                docs[qid] = SourceDocument(text=ocr_text, status="ocr_fallback")
            else:
                docs[qid] = SourceDocument(text="", status="unverifiable_scan")
            continue

        rel_path = rec.get("file_path")
        native = _extract_native_text(data_dir / str(rel_path), archetype) if rel_path else ""
        if native.strip():
            docs[qid] = SourceDocument(text=native, status="native_text")
        elif ocr_text.strip():
            docs[qid] = SourceDocument(text=ocr_text, status="ocr_fallback")
        else:
            docs[qid] = SourceDocument(text="", status="empty_source")
    return docs


def is_pr_grounded(pr_value: str, source_text: str, mode: GroundingMode) -> bool:
    """Return True if non-empty PR# string is grounded in source_text under matching mode."""
    pr_clean = pr_value.strip()
    if not pr_clean or not source_text:
        return False
    if mode == "strict":
        return pr_clean.casefold() in source_text.casefold()
    pr_alnum = _normalize_alnum(pr_clean)
    src_alnum = _normalize_alnum(source_text)
    if mode == "alnum_norm":
        return bool(pr_alnum) and (pr_alnum in src_alnum)
    if mode == "token_all":
        pr_tokens = _extract_tokens(pr_clean)
        if not pr_tokens:
            return bool(pr_alnum) and (pr_alnum in src_alnum)
        src_tokens = set(_extract_tokens(source_text))
        return all(tok in src_tokens for tok in pr_tokens)
    raise ValueError(f"Unsupported grounding mode: {mode}")


def apply_pr_grounding_filter(
    items: list[dict[str, Any]],
    source_doc: SourceDocument,
    mode: GroundingMode,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Strip ungrounded PR# values to ''; leave unverifiable_scan quotes untouched."""
    if source_doc.status == "unverifiable_scan":
        return [dict(item) for item in items], 0, False

    filtered: list[dict[str, Any]] = []
    stripped = 0
    for item in items:
        copy_item = dict(item)
        pr_val = _norm_str(copy_item.get("PR #"))
        if pr_val and not is_pr_grounded(pr_val, source_doc.text, mode):
            copy_item["PR #"] = ""
            stripped += 1
        filtered.append(copy_item)
    return filtered, stripped, stripped > 0


def _parse_money_float(value: Any) -> float | None:
    num = _coerce_finite_float(value)
    if num is not None:
        return num
    if isinstance(value, str) and value.strip():
        return _coerce_finite_float(_strip_currency(value))
    return None


def _has_math_mismatch(items: list[dict[str, Any]], tol: float = _MATH_TOL) -> bool:
    for item in items:
        qty = _parse_money_float(item.get("Qty"))
        price = _parse_money_float(item.get("Cost Price"))
        amt = _parse_money_float(item.get("Amount"))
        if qty is None or price is None or amt is None:
            continue
        if abs((qty * price) - amt) > tol:
            return True
    return False


def _has_blank_mpn(items: list[dict[str, Any]]) -> bool:
    return any(_norm_str(item.get("Manufacturer Part Number")) == "" for item in items)


def extract_quote_guardrail_flags(
    pred_rec: dict[str, Any] | None,
    qs: QuoteScore,
    source_doc: SourceDocument,
) -> QuoteGuardrailFlags:
    """Compute all 6 deterministic structural/arithmetic/grounding flags for one quote."""
    norm = normalize_prediction_payload(pred_rec)
    check_items = qs.pred_items if qs.pred_items else norm.items
    pr_by_mode: dict[str, bool] = {}
    for mode in GROUNDING_MODES:
        _, _, ungrounded = apply_pr_grounding_filter(check_items, source_doc, mode)
        pr_by_mode[mode] = ungrounded

    flags = {
        "parse_failure": norm.parse_failure,
        "empty_items": (not norm.parse_failure) and norm.empty_items,
        "blank_mpn": (not norm.parse_failure) and _has_blank_mpn(check_items),
        "math_mismatch": (not norm.parse_failure) and _has_math_mismatch(norm.items),
        "post_hybrid_repaired": (not qs.raw_valid) and qs.hybrid_valid,
        "pr_ungrounded": pr_by_mode[CANONICAL_GROUNDING_MODE],
    }
    return QuoteGuardrailFlags(
        quote_id=qs.quote_id,
        flags=flags,
        pr_ungrounded_by_mode=pr_by_mode,
        source_status=source_doc.status,
        min_confidence=norm.min_confidence,
        missing_confidence_items=norm.missing_confidence_items,
        parse_failure=norm.parse_failure,
    )


def _pr_arrays(
    scores: list[QuoteScore],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tp = np.array([s.field_tp["PR #"] for s in scores], dtype=np.float64)
    pr = np.array([s.field_pred["PR #"] for s in scores], dtype=np.float64)
    gt = np.array([s.field_gt["PR #"] for s in scores], dtype=np.float64)
    em = np.array(
        [
            float(
                s.field_pred["PR #"] == s.field_gt["PR #"]
                and s.field_tp["PR #"] == s.field_gt["PR #"]
            )
            for s in scores
        ],
        dtype=np.float64,
    )
    blank = np.array([float(s.blank_pr) for s in scores], dtype=np.float64)
    halluc = np.array([float(s.pr_hallucination) for s in scores], dtype=np.float64)
    n3_gt = np.array([float(s.n3_gt_nonempty_items) for s in scores], dtype=np.float64)
    n3_ab = np.array([float(s.n3_false_abstentions) for s in scores], dtype=np.float64)
    return tp, pr, gt, em, halluc, n3_ab, np.stack([blank, n3_gt], axis=0)


def _safe_ratio_vec(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _ci_bundle(point: float, deltas: np.ndarray, n_boot: int) -> dict[str, float]:
    low, high = np.percentile(deltas, [2.5, 97.5])
    p_le = (int(np.sum(deltas <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(deltas >= 0.0)) + 1) / (n_boot + 1)
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "delta": round(float(point), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "p_value": round(float(p_val), 6),
    }


def _bootstrap_pr_deltas(
    before_scores: list[QuoteScore],
    after_scores: list[QuoteScore],
    idx: np.ndarray,
) -> dict[str, Any]:
    n_boot = idx.shape[0]
    tp_b, pr_b, gt_b, em_b, hal_b, ab_b, dens_b = _pr_arrays(before_scores)
    tp_a, pr_a, gt_a, em_a, hal_a, ab_a, _ = _pr_arrays(after_scores)
    blank_arr, n3_gt_arr = dens_b[0], dens_b[1]

    f1_pt = _f1_score(
        _safe_div(float(tp_a.sum()), float(pr_a.sum())),
        _safe_div(float(tp_a.sum()), float(gt_a.sum())),
    ) - _f1_score(
        _safe_div(float(tp_b.sum()), float(pr_b.sum())),
        _safe_div(float(tp_b.sum()), float(gt_b.sum())),
    )
    f1_deltas = _micro_f1_vec(
        tp_a[idx].sum(axis=1), pr_a[idx].sum(axis=1), gt_a[idx].sum(axis=1)
    ) - _micro_f1_vec(tp_b[idx].sum(axis=1), pr_b[idx].sum(axis=1), gt_b[idx].sum(axis=1))

    em_pt = float(np.mean(em_a) - np.mean(em_b))
    em_deltas = np.mean(em_a[idx], axis=1) - np.mean(em_b[idx], axis=1)

    n4_pt = _safe_div(float(hal_a.sum()), float(blank_arr.sum())) - _safe_div(
        float(hal_b.sum()), float(blank_arr.sum())
    )
    blank_sum = blank_arr[idx].sum(axis=1)
    n4_deltas = _safe_ratio_vec(hal_a[idx].sum(axis=1), blank_sum) - _safe_ratio_vec(
        hal_b[idx].sum(axis=1), blank_sum
    )

    n3_pt = _safe_div(float(ab_a.sum()), float(n3_gt_arr.sum())) - _safe_div(
        float(ab_b.sum()), float(n3_gt_arr.sum())
    )
    n3_sum = n3_gt_arr[idx].sum(axis=1)
    n3_deltas = _safe_ratio_vec(ab_a[idx].sum(axis=1), n3_sum) - _safe_ratio_vec(
        ab_b[idx].sum(axis=1), n3_sum
    )

    b_em = int(np.sum((em_a == 1.0) & (em_b == 0.0)))
    c_em = int(np.sum((em_b == 1.0) & (em_a == 0.0)))
    b_n4 = int(np.sum((blank_arr == 1.0) & (hal_b == 1.0) & (hal_a == 0.0)))
    c_n4 = int(np.sum((blank_arr == 1.0) & (hal_b == 0.0) & (hal_a == 1.0)))

    return {
        "pr_f1_delta": _ci_bundle(f1_pt, f1_deltas, n_boot),
        "pr_em_delta": _ci_bundle(em_pt, em_deltas, n_boot),
        "n4_halluc_delta": _ci_bundle(n4_pt, n4_deltas, n_boot),
        "n3_abstain_delta": _ci_bundle(n3_pt, n3_deltas, n_boot),
        "pr_em_mcnemar": exact_mcnemar(b_em, c_em),
        "n4_halluc_mcnemar": exact_mcnemar(b_n4, c_n4),
    }


def _pr_snapshot(scores: list[QuoteScore]) -> dict[str, Any]:
    total = len(scores)
    tp = sum(s.field_tp["PR #"] for s in scores)
    pr_tot = sum(s.field_pred["PR #"] for s in scores)
    gt_tot = sum(s.field_gt["PR #"] for s in scores)
    em = sum(
        1
        for s in scores
        if s.field_pred["PR #"] == s.field_gt["PR #"] and s.field_tp["PR #"] == s.field_gt["PR #"]
    )
    blank_n = sum(1 for s in scores if s.blank_pr)
    hal_n = sum(1 for s in scores if s.pr_hallucination)
    n3_gt = sum(s.n3_gt_nonempty_items for s in scores)
    n3_ab = sum(s.n3_false_abstentions for s in scores)
    return {
        "pr_f1": round(_f1_score(_safe_div(tp, pr_tot), _safe_div(tp, gt_tot)), 4),
        "pr_em": round(_safe_div(em, total), 4),
        "n4_hallucination_rate": round(_safe_div(hal_n, blank_n), 4),
        "n4_hallucination_quotes": hal_n,
        "n4_blank_pr_quotes": blank_n,
        "n4_wilson_ci": wilson_ci(hal_n, blank_n),
        "n3_false_abstention_rate": round(_safe_div(n3_ab, n3_gt), 4),
        "n3_false_abstention_items": n3_ab,
        "n3_gt_nonempty_items": n3_gt,
    }


def _score_counterfactual_pr(
    manifest_rec: dict[str, Any],
    base_qs: QuoteScore,
    filtered_items: list[dict[str, Any]],
) -> QuoteScore:
    f_tp, f_pred, f_gt, _, n3_ne, n3_ab = _score_single_items(filtered_items, base_qs.gt_items)
    blank_pr, pr_halluc, _, _, _, _ = _evaluate_edge_case_flags(
        manifest_rec, filtered_items, base_qs.gt_items
    )
    return QuoteScore(
        **{
            **base_qs.__dict__,
            "field_tp": f_tp,
            "field_pred": f_pred,
            "field_gt": f_gt,
            "blank_pr": blank_pr,
            "pr_hallucination": pr_halluc,
            "n3_gt_nonempty_items": n3_ne,
            "n3_false_abstentions": n3_ab,
            "pred_items": filtered_items,
        }
    )


def _quote_has_any_error(qs: QuoteScore) -> bool:
    exact_counts = all(
        qs.field_pred[f] == qs.field_gt[f] and qs.field_tp[f] == qs.field_gt[f]
        for f in _ITEM_FIELDS
    )
    return not (exact_counts and qs.ship_em)


def _capture_metrics(flagged: list[bool], errors: list[bool]) -> dict[str, Any]:
    tp = sum(1 for f, e in zip(flagged, errors, strict=True) if f and e)
    fp = sum(1 for f, e in zip(flagged, errors, strict=True) if f and not e)
    fn = sum(1 for f, e in zip(flagged, errors, strict=True) if not f and e)
    tn = sum(1 for f, e in zip(flagged, errors, strict=True) if not f and not e)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(_f1_score(prec, rec), 4),
        "false_alarm_rate": round(_safe_div(fp, fp + tn), 4),
        "silent_error_miss_rate": round(_safe_div(fn, tp + fn), 4),
    }


def _summarize_guardrail_b(
    ev: ContenderEvaluation,
    flags_list: list[QuoteGuardrailFlags],
) -> dict[str, Any]:
    total = len(flags_list)
    flagged_bools = [qf.any_flag for qf in flags_list]
    any_errors = [_quote_has_any_error(qs) for qs in ev.quote_scores]
    mpn_errors = [not qs.mpn_em for qs in ev.quote_scores]
    per_flag = {}
    for fname in FLAG_NAMES:
        cnt = sum(1 for qf in flags_list if qf.flags[fname])
        per_flag[fname] = {"count": cnt, "rate": round(_safe_div(cnt, total), 4)}
    return {
        "total_quotes": total,
        "flagged_quotes": sum(flagged_bools),
        "flagged_quote_rate": round(_safe_div(sum(flagged_bools), total), 4),
        "per_flag": per_flag,
        "quote_error_capture": _capture_metrics(flagged_bools, any_errors),
        "mpn_error_capture": _capture_metrics(flagged_bools, mpn_errors),
    }


def levenshtein_ratio(a: str, b: str) -> float:
    """Compute normalized Levenshtein edit similarity in [0.0, 1.0]."""
    if not a and not b:
        return 1.0
    max_len = max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return 1.0 - (prev[-1] / max_len)


def _exact_word_in_source(token: str, haystack: str) -> bool:
    if len(token) < 3 or not haystack:
        return False
    pattern = rf"(?<![a-z0-9]){re.escape(token.lower())}(?![a-z0-9])"
    return bool(re.search(pattern, haystack.lower()))


def _mask_gt_mpn(haystack: str, gt_mpn: str) -> str:
    if not gt_mpn or not haystack:
        return haystack
    masked = re.sub(re.escape(gt_mpn), "\x00", haystack, flags=re.IGNORECASE)
    g_alnum = _normalize_alnum(gt_mpn)
    if len(g_alnum) >= 3:
        fuzzy = r"[^a-z0-9]*".join(re.escape(ch) for ch in g_alnum)
        masked = re.sub(fuzzy, "\x00", masked, flags=re.IGNORECASE)
    return masked


def _appears_in_source(token: str, haystack: str) -> bool:
    if not token or not haystack:
        return False
    if _exact_word_in_source(token, haystack):
        return True
    tok_alnum = _normalize_alnum(token)
    hay_alnum = _normalize_alnum(haystack)
    return len(tok_alnum) >= 4 and (tok_alnum in hay_alnum)


def _is_vendor_sku_hit(
    p_clean: str,
    g_clean: str,
    is_pred_in_gt: bool,
    is_gt_in_pred: bool,
    haystack: str,
) -> bool:
    if is_pred_in_gt:
        return _appears_in_source(p_clean, _mask_gt_mpn(haystack, g_clean))
    if is_gt_in_pred:
        return _exact_word_in_source(p_clean, haystack)
    return _appears_in_source(p_clean, haystack)


def classify_mpn_mismatch(
    pred_mpn: str,
    gt_mpn: str,
    source_text: str,
    pred_desc: str = "",
) -> str:
    """Classify one aligned MPN mismatch into a mutually exclusive root-cause bucket."""
    p_clean = _norm_str(pred_mpn)
    g_clean = _norm_str(gt_mpn)
    if not p_clean:
        return "blank_omitted"
    p_alnum = _normalize_alnum(p_clean)
    g_alnum = _normalize_alnum(g_clean)
    if p_alnum and p_alnum == g_alnum:
        return "format_or_char_mutation"
    haystack = f"{source_text}\n{pred_desc}"
    both_ge2 = len(p_alnum) >= 2 and len(g_alnum) >= 2
    is_pred_in_gt = both_ge2 and (p_alnum in g_alnum)
    is_gt_in_pred = both_ge2 and (g_alnum in p_alnum)
    if _is_vendor_sku_hit(p_clean, g_clean, is_pred_in_gt, is_gt_in_pred, haystack):
        return "vendor_sku_or_wrong_column"
    if is_pred_in_gt or is_gt_in_pred:
        return "truncation_or_affix_drift"
    if levenshtein_ratio(p_clean.lower(), g_clean.lower()) >= 0.6:
        return "format_or_char_mutation"
    return "hallucinated_or_synthetic_drift"


def compute_mpn_failure_taxonomy(
    ev: ContenderEvaluation,
    source_docs: dict[str, SourceDocument],
) -> dict[str, Any]:
    """Produce exact counts, percentages, and samples for all MPN errors of one contender."""
    counts = {bucket: 0 for bucket in TAXONOMY_BUCKETS}
    samples: dict[str, list[dict[str, str]]] = {bucket: [] for bucket in TAXONOMY_BUCKETS}
    total_gt_items = 0
    exact_mpn_matches = 0
    split_total = sum(1 for qs in ev.quote_scores if qs.split)
    split_ok = sum(1 for qs in ev.quote_scores if qs.split and qs.split_consolidated)

    for qs in ev.quote_scores:
        total_gt_items += len(qs.gt_items)
        matched, extra_pred, missing_gt = _align_items(qs.pred_items, qs.gt_items)
        src_text = source_docs[qs.quote_id].text if qs.quote_id in source_docs else ""
        for pred, gt in matched:
            p_mpn = _norm_str(pred.get("Manufacturer Part Number"))
            g_mpn = _norm_str(gt.get("Manufacturer Part Number"))
            if p_mpn == g_mpn:
                exact_mpn_matches += 1
                continue
            bucket = classify_mpn_mismatch(
                p_mpn, g_mpn, src_text, _norm_str(pred.get("Item Description"))
            )
            counts[bucket] += 1
            if len(samples[bucket]) < 5:
                samples[bucket].append({"quote_id": qs.quote_id, "pred": p_mpn, "gt": g_mpn})
        drop_n = len(extra_pred) + len(missing_gt)
        if drop_n:
            counts["item_count_or_alignment_drop"] += drop_n
            if len(samples["item_count_or_alignment_drop"]) < 5:
                samples["item_count_or_alignment_drop"].append(
                    {
                        "quote_id": qs.quote_id,
                        "extra_pred": str(len(extra_pred)),
                        "missing_gt": str(len(missing_gt)),
                    }
                )

    total_errors = sum(counts.values())
    buckets = {
        b: {
            "count": counts[b],
            "pct_of_errors": round(_safe_div(counts[b], total_errors) * 100.0, 2),
            "samples": samples[b],
        }
        for b in TAXONOMY_BUCKETS
    }
    return {
        "contender_id": ev.spec.contender_id,
        "label": ev.spec.label,
        "total_gt_items": total_gt_items,
        "exact_mpn_matches": exact_mpn_matches,
        "total_errors": total_errors,
        "mpn_f1": ev.overall["fields"]["Manufacturer Part Number"]["f1"],
        "mpn_em": ev.overall["fields"]["Manufacturer Part Number"]["exact_match"],
        "split_shipment_ok": split_ok,
        "split_shipment_total": split_total,
        "buckets": buckets,
    }


def simulate_contender_guardrails(
    ev: ContenderEvaluation,
    manifest_records: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
    source_docs: dict[str, SourceDocument],
    *,
    boot_idx: np.ndarray,
) -> tuple[dict[str, Any], dict[str, QuoteGuardrailFlags]]:
    """Run Guardrail A (3 modes) and Guardrail B on one contender evaluation."""
    manifest_by_id = {str(r["quote_id"]): r for r in manifest_records}
    before_scores = ev.quote_scores
    baseline_pr = _pr_snapshot(before_scores)
    guardrail_a: dict[str, Any] = {}

    for mode in GROUNDING_MODES:
        after_scores: list[QuoteScore] = []
        stripped_items = 0
        flagged_quotes = 0
        for qs in before_scores:
            sdoc = source_docs[qs.quote_id]
            filtered, stripped, ungrounded = apply_pr_grounding_filter(qs.pred_items, sdoc, mode)
            stripped_items += stripped
            flagged_quotes += int(ungrounded)
            after_scores.append(
                _score_counterfactual_pr(manifest_by_id[qs.quote_id], qs, filtered)
            )
        guardrail_a[mode] = {
            "before": baseline_pr,
            "after": _pr_snapshot(after_scores),
            "stripped_pr_items": stripped_items,
            "ungrounded_quotes": flagged_quotes,
            "deltas": _bootstrap_pr_deltas(before_scores, after_scores, boot_idx),
        }

    flags_by_qid: dict[str, QuoteGuardrailFlags] = {}
    flags_list: list[QuoteGuardrailFlags] = []
    for qs in before_scores:
        qf = extract_quote_guardrail_flags(pred_by_id.get(qs.quote_id), qs, source_docs[qs.quote_id])
        flags_by_qid[qs.quote_id] = qf
        flags_list.append(qf)

    unverifiable_n = sum(1 for qf in flags_list if qf.source_status == "unverifiable_scan")
    result = {
        "key": f"{ev.spec.split}:{ev.spec.contender_id}",
        "contender_id": ev.spec.contender_id,
        "label": ev.spec.label,
        "split": ev.spec.split,
        "tier": ev.spec.tier,
        "modality": ev.spec.modality,
        "unverifiable_scan_quotes": unverifiable_n,
        "guardrail_a_modes": guardrail_a,
        "guardrail_b_structural": _summarize_guardrail_b(ev, flags_list),
    }
    return result, flags_by_qid


def run_guardrail_simulation(
    repo_root: Path,
    manifests: dict[str, list[dict[str, Any]]],
    evals: dict[str, ContenderEvaluation],
    pred_maps: dict[str, dict[str, dict[str, Any]]],
    *,
    n_boot: int = 10000,
    seed: int = 2027,
) -> tuple[dict[str, Any], dict[str, dict[str, QuoteGuardrailFlags]]]:
    """Run Issue #2 simulation across all Tier-R contenders plus key Tier-S benchmarks."""
    tier_r_docs = load_source_texts(
        manifests["tier_r_35"],
        repo_root / "benchmarks/data/real_world",
        repo_root / "benchmarks/runs/real_world/azure/doc_intel_markdown.jsonl",
    )
    tier_s_docs = load_source_texts(
        manifests["tier_s_500"],
        repo_root / "benchmarks/data/test",
        repo_root / "benchmarks/runs/synthetic/azure/doc_intel_markdown.jsonl",
    )
    rng = np.random.default_rng(seed)
    boot_idx_r = rng.integers(0, max(1, len(manifests["tier_r_35"])), size=(n_boot, len(manifests["tier_r_35"]))) if manifests["tier_r_35"] else np.zeros((1, 0), dtype=int)
    boot_idx_s = rng.integers(0, max(1, len(manifests["tier_s_500"])), size=(n_boot, len(manifests["tier_s_500"]))) if manifests["tier_s_500"] else np.zeros((1, 0), dtype=int)

    target_keys = sorted(k for k in evals if k.startswith("tier_r_35:")) + [
        k for k in TIER_S_BENCHMARK_KEYS if k in evals
    ]
    contender_results: list[dict[str, Any]] = []
    tier_r_flags: dict[str, dict[str, QuoteGuardrailFlags]] = {}

    for key in target_keys:
        ev = evals[key]
        is_r = ev.spec.split == "tier_r_35"
        m_recs = manifests[ev.spec.split]
        docs = tier_r_docs if is_r else tier_s_docs
        b_idx = boot_idx_r if is_r else boot_idx_s
        if not m_recs:
            continue
        res, flags_map = simulate_contender_guardrails(
            ev, m_recs, pred_maps[key], docs, boot_idx=b_idx
        )
        contender_results.append(res)
        if is_r:
            tier_r_flags[key] = flags_map

    forensics: dict[str, Any] = {}
    if "tier_r_35:E" in evals and "tier_r_35:B" in evals:
        forensics["tier_r_E"] = compute_mpn_failure_taxonomy(evals["tier_r_35:E"], tier_r_docs)
        forensics["tier_r_B"] = compute_mpn_failure_taxonomy(evals["tier_r_35:B"], tier_r_docs)

    source_status_r: dict[str, int] = {}
    for doc in tier_r_docs.values():
        source_status_r[doc.status] = source_status_r.get(doc.status, 0) + 1

    payload = {
        "config": {
            "n_boot": n_boot,
            "seed": seed,
            "canonical_grounding_mode": CANONICAL_GROUNDING_MODE,
            "grounding_modes": list(GROUNDING_MODES),
            "math_mismatch_tolerance": _MATH_TOL,
            "tier_r_source_status_counts": dict(sorted(source_status_r.items())),
        },
        "contenders": contender_results,
        "e_vs_b_forensics": forensics,
    }
    return payload, tier_r_flags
