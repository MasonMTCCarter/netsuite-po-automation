"""Deterministic 8-case manual spot-check packet generator (Check 6)."""

from __future__ import annotations

from typing import Any

from benchmarks.analysis.metrics import ContenderEvaluation, QuoteScore
from benchmarks.evaluate import _norm_str


def _quote_map(ev: ContenderEvaluation | None) -> dict[str, QuoteScore]:
    if ev is None:
        return {}
    return {qs.quote_id: qs for qs in ev.quote_scores}


def _format_item_summary(items: list[dict[str, Any]], max_rows: int = 6) -> str:
    if not items:
        return "_(0 items extracted)_"
    lines: list[str] = []
    for idx, it in enumerate(items[:max_rows], start=1):
        mpn = _norm_str(it.get("Manufacturer Part Number")) or "<blank>"
        pr = _norm_str(it.get("PR #")) or "<blank>"
        qty = it.get("Qty", "")
        price = it.get("Cost Price", "")
        amt = it.get("Amount", "")
        desc = _norm_str(it.get("Item Description"))[:48]
        lines.append(
            f"  - [{idx}] MPN=`{mpn}` | Qty={qty} | Price={price} | Amt={amt} | PR#=`{pr}` | {desc}"
        )
    if len(items) > max_rows:
        lines.append(f"  - ... (+{len(items) - max_rows} more rows; total={len(items)})")
    return "\n".join(lines)


def _render_side_block(title: str, qs: QuoteScore | None) -> list[str]:
    if qs is None:
        return [f"**{title}:** _(contender not available)_", ""]
    status = "OK"
    if not qs.present:
        status = "MISSING from predictions.jsonl"
    elif qs.error_flag:
        status = "ERROR row"
    elif qs.invalid_json:
        status = "INVALID / TRUNCATED JSON"
    return [
        (
            f"**{title}** (`{status}`, raw_valid={qs.raw_valid}, hybrid_valid={qs.hybrid_valid}, "
            f"MPN_F1={qs.mpn_f1:.3f}, items={len(qs.pred_items)}, ship={qs.pred_ship}):"
        ),
        _format_item_summary(qs.pred_items),
        "",
    ]


def _pick_first_matching(
    evals: dict[str, ContenderEvaluation],
    key: str,
    predicate: Any,
) -> QuoteScore | None:
    ev = evals.get(key)
    if ev is None:
        return None
    matches = [qs for qs in sorted(ev.quote_scores, key=lambda q: q.quote_id) if predicate(qs)]
    return matches[0] if matches else None


def _case_scanned(evals: dict[str, ContenderEvaluation]) -> list[str]:
    key_a, key_b = "tier_r_35:F2", "tier_r_35:F2-Vision"
    qs = _pick_first_matching(
        evals, key_a, lambda q: q.archetype == "scanned_pdf" and not q.mpn_em
    ) or _pick_first_matching(evals, key_a, lambda q: q.archetype == "scanned_pdf")
    if qs is None:
        return ["### Case 1: `scanned_pdf`", "_(No matching quote found.)_", ""]
    qb = _quote_map(evals.get(key_b)).get(qs.quote_id)
    lines = [
        f"### Case 1: `scanned_pdf` — `{qs.quote_id}`",
        f"Ground truth: {len(qs.gt_items)} items, ship={qs.gt_ship}.",
        _format_item_summary(qs.gt_items),
        "",
    ]
    lines += _render_side_block("F2 (OCR Markdown)", qs)
    lines += _render_side_block("F2-Vision (Page JPEGs)", qb)
    return lines


def _case_multipage(evals: dict[str, ContenderEvaluation]) -> list[str]:
    key_lo, key_hi = "tier_s_500:F2_max2500", "tier_s_500:F2"
    qs = _pick_first_matching(
        evals, key_lo, lambda q: q.archetype == "multipage_pdf" and q.invalid_json
    ) or _pick_first_matching(evals, key_lo, lambda q: q.archetype == "multipage_pdf")
    if qs is None:
        return ["### Case 2: `multipage_pdf`", "_(No matching quote found.)_", ""]
    qb = _quote_map(evals.get(key_hi)).get(qs.quote_id)
    lines = [
        f"### Case 2: `multipage_pdf` (2500-token truncation recovery) — `{qs.quote_id}`",
        f"Ground truth: {len(qs.gt_items)} items, ship={qs.gt_ship}.",
        _format_item_summary(qs.gt_items, max_rows=4),
        "",
    ]
    lines += _render_side_block("F2_max2500", qs)
    lines += _render_side_block("F2 (6144)", qb)
    return lines


def _case_split_shipment(evals: dict[str, ContenderEvaluation]) -> list[str]:
    key_a, key_b = "tier_r_35:F2", "tier_r_35:G5"
    qs = _pick_first_matching(
        evals, key_a, lambda q: q.split and not q.split_consolidated
    ) or _pick_first_matching(evals, key_a, lambda q: q.split)
    if qs is None:
        return ["### Case 3: Split Shipment", "_(No matching quote found.)_", ""]
    qb = _quote_map(evals.get(key_b)).get(qs.quote_id)
    lines = [
        f"### Case 3: Split Shipment Consolidation — `{qs.quote_id}`",
        f"Ground truth: {len(qs.gt_items)} items, ship={qs.gt_ship}.",
        _format_item_summary(qs.gt_items),
        "",
    ]
    lines += _render_side_block("F2 (Azure GPT-4.1-mini Text)", qs)
    lines += _render_side_block("G5 (GPT-6 Luna)", qb)
    return lines


def _case_blank_pr_hallucination(evals: dict[str, ContenderEvaluation]) -> list[str]:
    opus_map = _quote_map(evals.get("tier_r_35:G8"))
    sonnet_map = _quote_map(evals.get("tier_r_35:G4"))
    qids = sorted(
        qid
        for qid, q_op in opus_map.items()
        if q_op.blank_pr and q_op.pr_hallucination and qid in sonnet_map and not sonnet_map[qid].pr_hallucination
    )
    if not qids:
        qids = sorted(qid for qid, q_op in opus_map.items() if q_op.blank_pr and q_op.pr_hallucination)
    if not qids:
        qids = sorted(qid for qid, q_op in opus_map.items() if q_op.blank_pr)
    if not qids:
        return ["### Case 4: Blank-PR Hallucination", "_(No matching quote found.)_", ""]
    qid = qids[0]
    qa = opus_map[qid]
    lines = [
        f"### Case 4: Blank-PR Hallucination (`claude-opus-5-5` vs. `claude-sonnet-5`) — `{qid}`",
        f"Ground truth: {len(qa.gt_items)} items (`blank_pr=True`).",
        _format_item_summary(qa.gt_items),
        "",
    ]
    lines += _render_side_block("G8 (claude-opus-5-5)", qa)
    lines += _render_side_block("G4 (claude-sonnet-5)", sonnet_map.get(qid))
    return lines


def _case_freight_leakage(evals: dict[str, ContenderEvaluation]) -> list[str]:
    candidates = [
        ("tier_r_35:CF-Llama4-Scout", "CF-Llama4-Scout (Tier-R)"),
        ("tier_r_35:F2", "F2 (Azure GPT-4.1-mini Text)"),
        ("tier_r_35:Cohere-Command-A-Text", "Cohere-Command-A-Text"),
        ("tier_s_500:F1", "F1 (Azure Doc Intel, Tier-S)"),
        ("tier_s_500:C", "C (Qwen2.5-VL-3B, Tier-S)"),
    ]
    chosen_label = ""
    qs: QuoteScore | None = None
    for key, label in candidates:
        match = _pick_first_matching(evals, key, lambda q: q.freight and q.freight_leakage)
        if match is not None:
            qs = match
            chosen_label = label
            break
    if qs is None:
        qs = _pick_first_matching(evals, "tier_r_35:F2", lambda q: q.freight)
        chosen_label = "F2 (Azure GPT-4.1-mini Text)"
    if qs is None:
        return ["### Case 5: Freight / Tax Leakage", "_(No matching quote found.)_", ""]
    ref_key = "tier_r_35:G2" if qs.quote_id.startswith("real_") else "tier_s_500:F2"
    ref_label = "G2 (Gemini Helium)" if qs.quote_id.startswith("real_") else "F2 (Azure GPT-4.1-mini 6144)"
    qb = _quote_map(evals.get(ref_key)).get(qs.quote_id)
    lines = [
        f"### Case 5: Freight / Tax Leakage — `{qs.quote_id}`",
        f"Ground truth: {len(qs.gt_items)} items, shipping_cost={qs.gt_ship}.",
        _format_item_summary(qs.gt_items),
        "",
    ]
    lines += _render_side_block(chosen_label, qs)
    lines += _render_side_block(ref_label, qb)
    return lines


def _case_dell_bundle(evals: dict[str, ContenderEvaluation]) -> list[str]:
    qid = "real_gov_seed_dell_scanned_pdf_05"
    txt_map = _quote_map(evals.get("tier_r_35:Cohere-Command-A-Text"))
    vis_map = _quote_map(evals.get("tier_r_35:Cohere-Command-A-Plus-Vision"))
    qa = txt_map.get(qid)
    if qa is None:
        return ["### Case 6: Dell Bundle Explosion", "_(Target Dell quote missing.)_", ""]
    lines = [
        f"### Case 6: Dell Bundle Explosion (`command-a-03-2025` vs. `command-a-plus-05-2026`) — `{qid}`",
        f"Ground truth: {len(qa.gt_items)} item (single configured bundle SKU), ship={qa.gt_ship}.",
        _format_item_summary(qa.gt_items),
        "",
    ]
    lines += _render_side_block("Cohere-Command-A-Text (03-2025)", qa)
    lines += _render_side_block("Cohere-Command-A-Plus-Vision (05-2026)", vis_map.get(qid))
    return lines


def _case_mcmaster_abstention(evals: dict[str, ContenderEvaluation]) -> list[str]:
    astra_map = _quote_map(evals.get("tier_r_35:G7"))
    luna_map = _quote_map(evals.get("tier_r_35:G5"))
    qids = sorted(qid for qid in astra_map if "mcmaster" in qid.lower())
    if not qids:
        return ["### Case 7: McMaster MPN Abstention", "_(No McMaster quotes found.)_", ""]
    qid = qids[0]
    qa = astra_map[qid]
    lines = [
        f"### Case 7: McMaster `Product`-Column MPN Abstention (`gpt-6.3-astra` vs. `gpt-6-luna`) — `{qid}`",
        f"Ground truth: {len(qa.gt_items)} items.",
        _format_item_summary(qa.gt_items),
        "",
    ]
    lines += _render_side_block("G7 (gpt-6.3-astra)", qa)
    lines += _render_side_block("G5 (gpt-6-luna)", luna_map.get(qid))
    return lines


def _case_gemini_neon_truncation(evals: dict[str, ContenderEvaluation]) -> list[str]:
    neon_map = _quote_map(evals.get("tier_r_35:G9"))
    target = next(
        (
            qs
            for qs in sorted(neon_map.values(), key=lambda q: q.quote_id)
            if qs.invalid_json or not qs.present or qs.error_flag
        ),
        None,
    )
    if target is None:
        return ["### Case 8: `gemini-4-neon` JSON Truncation / Missing Quote", "_(No missing/truncated quotes.)_", ""]
    opus_map = _quote_map(evals.get("tier_r_35:G8"))
    lines = [
        f"### Case 8: `gemini-4-neon` JSON Truncation / Dropped Output — `{target.quote_id}`",
        f"Ground truth: {len(target.gt_items)} items (`{target.archetype}`), ship={target.gt_ship}.",
        _format_item_summary(target.gt_items),
        "",
    ]
    lines += _render_side_block("G9 (gemini-4-neon)", target)
    lines += _render_side_block("G8 (claude-opus-5-5 reference)", opus_map.get(target.quote_id))
    return lines


def generate_spot_check_markdown(evals: dict[str, ContenderEvaluation]) -> str:
    """Build deterministic 8-case spot-check audit packet markdown."""
    sections = [
        "# Manual Spot-Check Audit Packet (Methodological Check 6)",
        "",
        "Eight deterministically selected quote-level comparisons contrasting raw ground truth against key model failure modes and recoveries.",
        "",
    ]
    for builder in (
        _case_scanned,
        _case_multipage,
        _case_split_shipment,
        _case_blank_pr_hallucination,
        _case_freight_leakage,
        _case_dell_bundle,
        _case_mcmaster_abstention,
        _case_gemini_neon_truncation,
    ):
        sections.extend(builder(evals))
    return "\n".join(sections).rstrip() + "\n"
