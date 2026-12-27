"""Locked Markdown table generator for symposium_tables.md."""

from __future__ import annotations

from typing import Any


def _fmt(val: float | int | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def _leakage_section(leakage: dict[str, Any]) -> list[str]:
    status = "PASS (0 overlaps across all 5 keys)" if leakage["passed"] else "FAIL (overlap detected!)"
    lines = [
        "## 1. Train / Test Leakage Audit (Check 1)",
        "",
        f"**Status:** {status} (train={leakage['train_quotes']}, test={leakage['test_quotes']})",
        "",
        "| Key | Train Unique | Test Unique | Overlap |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, info in leakage["keys"].items():
        lines.append(
            f"| `{key}` | {info['train_unique']} | {info['test_unique']} | {info['overlap_count']} |"
        )
    lines.append("")
    return lines


def _leaderboard_table(title: str, rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        title,
        "",
        "| ID | Label | Modality | Max Tok | Executed | Raw Valid | Hybrid Valid | MPN F1 (95% CI) | Non-MP MPN F1 | PR Halluc (N4) | Freight Leak | Split OK | Med Lat (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        ov = row["overall"]
        ci = row["bootstrap_mpn_ci"]
        mpn_str = f"{_fmt(ov['fields']['Manufacturer Part Number']['f1'])} [{_fmt(ci['low'], 3)}, {_fmt(ci['high'], 3)}]"
        integ = row["integrity"]
        exec_str = f"{integ['executed_ok']}/{integ['total_manifest_quotes']}"
        max_tok = str(row["max_tokens"]) if row["max_tokens"] is not None else "—"
        lines.append(
            f"| `{row['contender_id']}` | {row['label']} | `{row['modality']}` | {max_tok} | {exec_str} "
            f"| {_fmt(ov['hybrid_ablation']['raw_schema_pass_rate'])} "
            f"| {_fmt(ov['hybrid_ablation']['post_hybrid_validity_rate'])} "
            f"| {mpn_str} "
            f"| {_fmt(row['non_multipage']['fields']['Manufacturer Part Number']['f1'])} "
            f"| {_fmt(ov['pr_hallucination_rate'])} "
            f"| {_fmt(ov['freight_tax_leakage_rate'])} "
            f"| {_fmt(ov['split_shipment_consolidation_accuracy'])} "
            f"| {_fmt(ov['latency_s']['median'], 2)} |"
        )
    lines.append("")
    return lines


def _executed_only_section(contenders: list[dict[str, Any]]) -> list[str]:
    partial = [r for r in contenders if r["executed_only"] is not None]
    lines = [
        "## 5. Fixed-Denominator vs. Executed-Only Comparison",
        "",
        "| Split | ID | Executed/Total | Err | Invalid JSON | Missing | Trunc | Full MPN F1 | Exec-Only MPN F1 | Full Hybrid Valid | Exec-Only Hybrid Valid |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if not partial:
        lines.append("| — | All contenders completed 100% | — | — | — | — | — | — | — | — | — |")
    for r in partial:
        ig = r["integrity"]
        ov = r["overall"]
        ex = r["executed_only"]
        lines.append(
            f"| `{r['split']}` | `{r['contender_id']}` | {ig['executed_ok']}/{ig['total_manifest_quotes']} "
            f"| {ig['error_rows']} | {ig['invalid_json_rows']} | {ig['missing_quotes']} | {ig['truncated_rows']} "
            f"| {_fmt(ov['fields']['Manufacturer Part Number']['f1'])} "
            f"| {_fmt(ex['fields']['Manufacturer Part Number']['f1'])} "
            f"| {_fmt(ov['hybrid_ablation']['post_hybrid_validity_rate'])} "
            f"| {_fmt(ex['hybrid_ablation']['post_hybrid_validity_rate'])} |"
        )
    lines.append("")
    return lines


def _max_tokens_section(deltas: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 6. `max_tokens` Cliff Ablation (`2500` -> `6144`, Tier-S `n=500`)",
        "",
        "| Contender | MPN F1 (2500) | MPN F1 (6144) | Delta | Non-MP F1 (2500->6144) | Hybrid Valid (2500->6144) | Invalid JSON (2500->6144) |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for d in deltas:
        lines.append(
            f"| `{d['contender']}` | {_fmt(d['mpn_f1_2500'])} | {_fmt(d['mpn_f1_6144'])} "
            f"| {d['mpn_f1_delta']:+.4f} "
            f"| {_fmt(d['non_mp_mpn_f1_2500'])} -> {_fmt(d['non_mp_mpn_f1_6144'])} ({d['non_mp_mpn_f1_delta']:+.4f}) "
            f"| {_fmt(d['hybrid_validity_2500'])} -> {_fmt(d['hybrid_validity_6144'])} ({d['hybrid_validity_delta']:+.4f}) "
            f"| {d['invalid_json_2500']} -> {d['invalid_json_6144']} |"
        )
    lines.append("")
    return lines


def _paired_stats_section(pairs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 7. Headline Paired Statistical Tests (`B=10000`, `seed=2027`)",
        "",
        "| Pair | n | MPN F1 A | MPN F1 B | Delta (95% Boot CI) | Boot p | McNemar (b,c) | McNemar p | Perm p |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |",
    ]
    for p in pairs:
        if p.get("skipped"):
            lines.append(f"| {p['label']} | — | — | — | skipped ({p['reason']}) | — | — | — | — |")
            continue
        bs = p["bootstrap"]
        mc = p["mcnemar"]
        pm = p["permutation"]
        lines.append(
            f"| {p['label']} | {bs['n_quotes']} | {_fmt(bs['f1_a'])} | {_fmt(bs['f1_b'])} "
            f"| {bs['delta']:+.4f} [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}] "
            f"| {_fmt(bs['p_value'], 5)} "
            f"| ({mc['b']}, {mc['c']}) | {_fmt(mc['p_value'], 5)} | {_fmt(pm['p_value'], 5)} |"
        )
    lines.append("")
    return lines


def _wilson_section(contenders: list[dict[str, Any]]) -> list[str]:
    tier_r = [r for r in contenders if r["split"] == "tier_r_35" and r["tier"] != "routing_sweep"]
    lines = [
        "## 8. Tier-R 95% Wilson Score Intervals",
        "",
        "| ID | Post-Hybrid Validity (95% CI) | PR Hallucination N4 (95% CI) | Freight Leakage (95% CI) |",
        "| --- | --- | --- | --- |",
    ]
    for r in tier_r:
        wc = r["wilson_cis"]
        hv = wc["post_hybrid_validity_rate"]
        pr = wc["pr_hallucination_rate"]
        fr = wc["freight_tax_leakage_rate"]
        lines.append(
            f"| `{r['contender_id']}` "
            f"| {_fmt(hv['rate'])} [{_fmt(hv['low'], 3)}, {_fmt(hv['high'], 3)}] ({hv['k']}/{hv['n']}) "
            f"| {_fmt(pr['rate'])} [{_fmt(pr['low'], 3)}, {_fmt(pr['high'], 3)}] ({pr['k']}/{pr['n']}) "
            f"| {_fmt(fr['rate'])} [{_fmt(fr['low'], 3)}, {_fmt(fr['high'], 3)}] ({fr['k']}/{fr['n']}) |"
        )
    lines.append("")
    return lines


def _calibration_and_pr_section(contenders: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 9. Confidence Calibration (ECE / AUROC) & Two-Way PR# Abstention (`N3` / `N4`)",
        "",
        "*(N3 denominator counts matched GT items with a non-empty `PR #`, so it varies with each contender's item recall.)*",
        "",
        "| Split | ID | Items | ECE (10-bin) | Error AUROC | N4 Halluc (quotes) | N3 False Abstain (matched items) |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for r in contenders:
        cal = r["calibration"]
        pr = r["two_way_pr"]
        lines.append(
            f"| `{r['split']}` | `{r['contender_id']}` | {cal['n_items']} "
            f"| {_fmt(cal['ece'])} | {_fmt(cal['error_detection_auroc'])} "
            f"| {_fmt(pr['n4_hallucination_rate'])} ({pr['n4_hallucination_quotes']}/{pr['n4_blank_pr_quotes']}) "
            f"| {_fmt(pr['n3_false_abstention_rate'])} ({pr['n3_false_abstention_items']}/{pr['n3_gt_nonempty_items']}) |"
        )
    lines.append("")
    return lines


def _tara3_section(tara3_rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 10. 3-Pass Determinism (`TARa@3`)",
        "",
        "| Split | ID | Modality | Quotes | Exact 3-Pass Identical (`TARa@3`) | MPN F1 Mean ± SD (Spread) | Scanned MPN F1 Mean ± SD (Spread) |",
        "| --- | --- | --- | ---: | --- | --- | --- |",
    ]
    for row in tara3_rows:
        mod = row.get("modality", "—")
        if row.get("skipped"):
            lines.append(
                f"| `{row['split']}` | `{row['contender_id']}` | `{mod}` | — | skipped ({row['reason']}) | — | — |"
            )
            continue
        lines.append(
            f"| `{row['split']}` | `{row['contender_id']}` | `{mod}` | {row['total_quotes']} "
            f"| {_fmt(row['tara3_rate'])} ({row['all_identical_quotes']}/{row['total_quotes']}) "
            f"| {_fmt(row['mpn_f1_mean'])} ± {_fmt(row['mpn_f1_std'])} ({_fmt(row['mpn_f1_spread'])}) "
            f"| {_fmt(row['scanned_mpn_f1_mean'])} ± {_fmt(row['scanned_mpn_f1_std'])} ({_fmt(row['scanned_mpn_f1_spread'])}) |"
        )
    lines.append("")
    return lines


def _grouped_by_modality(section_title: str, rows: list[dict[str, Any]]) -> list[str]:
    lines = [section_title, ""]
    for modality in ("local_ocr", "cloud_ocr_md", "page_jpegs", "native_pdf"):
        subset = [r for r in rows if r["modality"] == modality]
        if subset:
            subset_sorted = sorted(
                subset,
                key=lambda r: r["overall"]["fields"]["Manufacturer Part Number"]["f1"],
                reverse=True,
            )
            lines.extend(_leaderboard_table(f"### Modality: `{modality}`", subset_sorted))
    return lines


def _guardrail_section(gh: dict[str, Any]) -> list[str]:
    lines = [
        "## 11. Issue #2: Counterfactual `PR #` Grounding, Error Capture & E-vs-B Forensics",
        "",
        "### 11a. Verbatim `PR #` Grounding Filter (Tier-R Contenders with `N4 > 0`)",
        "",
        "| ID | Mode | N4 Before -> After | N4 Delta (95% CI, McNemar p) | PR F1 Before -> After | N3 Before -> After | Stripped Items |",
        "| --- | --- | --- | --- | --- | --- | ---: |",
    ]
    rows = gh.get("hallucinating_tier_r", [])
    if not rows:
        lines.append("| — | No Tier-R PR# hallucinations detected | — | — | — | — | — |")
    for row in rows:
        for mode in ("strict", "alnum_norm", "token_all"):
            m = row["guardrail_a_modes"][mode]
            bef, aft = m["before"], m["after"]
            d_n4 = m["deltas"]["n4_halluc_delta"]
            mc = m["deltas"]["n4_halluc_mcnemar"]
            lines.append(
                f"| `{row['contender_id']}` | `{mode}` "
                f"| {_fmt(bef['n4_hallucination_rate'])} -> {_fmt(aft['n4_hallucination_rate'])} "
                f"| {d_n4['delta']:+.4f} [{d_n4['ci_low']:+.4f}, {d_n4['ci_high']:+.4f}], p={_fmt(mc['p_value'], 4)} "
                f"| {_fmt(bef['pr_f1'])} -> {_fmt(aft['pr_f1'])} "
                f"| {_fmt(bef['n3_false_abstention_rate'])} -> {_fmt(aft['n3_false_abstention_rate'])} "
                f"| {m['stripped_pr_items']} |"
            )
    lines.append("")

    forensics = gh.get("e_vs_b_forensics", {})
    if "tier_r_E" in forensics and "tier_r_B" in forensics:
        lines.extend(
            [
                "### 11b. Contender E vs. Contender B Tier-R MPN Failure Taxonomy",
                "",
                "| Failure Bucket | E Count (%) | B Count (%) |",
                "| --- | ---: | ---: |",
            ]
        )
        fe, fb = forensics["tier_r_E"], forensics["tier_r_B"]
        for bucket, e_info in fe["buckets"].items():
            b_info = fb["buckets"][bucket]
            lines.append(
                f"| `{bucket}` | {e_info['count']} ({e_info['pct_of_errors']:.1f}%) "
                f"| {b_info['count']} ({b_info['pct_of_errors']:.1f}%) |"
            )
        lines.append(
            f"| **Total Errors (MPN F1)** | **{fe['total_errors']} ({_fmt(fe['mpn_f1'])})** "
            f"| **{fb['total_errors']} ({_fmt(fb['mpn_f1'])})** |"
        )
        lines.append("")

    struct_rows = sorted(
        gh.get("structural_summary_tier_r", []),
        key=lambda r: r["quote_error_capture"]["recall"],
        reverse=True,
    )
    if struct_rows:
        lines.extend(
            [
                "### 11c. Structural & Arithmetic Error-Capture Matrix (Top 15 Tier-R by Recall)",
                "",
                "| ID | Flagged Rate | Quote Err P / R / F1 | False Alarm | Silent Miss | MPN Err Recall |",
                "| --- | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for r in struct_rows[:15]:
            qc = r["quote_error_capture"]
            mc = r["mpn_error_capture"]
            lines.append(
                f"| `{r['contender_id']}` | {_fmt(r['flagged_quote_rate'])} "
                f"| {_fmt(qc['precision'], 3)} / {_fmt(qc['recall'], 3)} / {_fmt(qc['f1'], 3)} "
                f"| {_fmt(qc['false_alarm_rate'], 3)} | {_fmt(qc['silent_error_miss_rate'], 3)} "
                f"| {_fmt(mc['recall'], 3)} |"
            )
        lines.append("")
    return lines


def _format_tau_span(taus: list[float]) -> str:
    if not taus:
        return "—"
    if len(taus) == 1:
        return _fmt(taus[0], 2)
    return f"{_fmt(min(taus), 2)}–{_fmt(max(taus), 2)}"


def _collapse_pareto_rows(rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], list[float]]]:
    grouped: dict[tuple[Any, ...], tuple[dict[str, Any], list[float]]] = {}
    for p in rows:
        key = (
            p["tier1_id"],
            p["tier2_id"],
            p["policy"],
            p["escalation_rate"],
            p["blended_cost_per_quote"],
            p["blended_mpn_f1"],
        )
        if key not in grouped:
            grouped[key] = (p, [])
        if p.get("tau") is not None:
            grouped[key][1].append(float(p["tau"]))
    return list(grouped.values())


def _cascade_section(ch: dict[str, Any]) -> list[str]:
    if ch.get("skipped"):
        return []
    lines = [
        "## 12. Issue #3: Offline Two-Stage Cascade Routing, Pareto Frontier & LOOCV",
        "",
        "### 12a. Cost-vs-Accuracy Pareto-Optimal Frontier (Deployable Policies & Baselines)",
        "",
        "*(Equivalent `tau` ties sharing the same `(Tier-1, Tier-2, policy, esc, cost, F1)` are grouped; `Non-Inf vs T2` tests against that row's paired `Tier-2`. Full weak-Pareto list is in `cascade_routing_simulation.json`.)*",
        "",
        "| Tier-1 -> Tier-2 | Policy | tau | Esc Rate | Blended MPN F1 | Cost/q ($) | Savings vs T2 | Mean Lat (s) | Oracle Cap | Non-Inf vs T2 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for p, taus in _collapse_pareto_rows(ch.get("pareto_frontier_cost", [])):
        tau_s = _format_tau_span(taus)
        cost_s = f"${p['blended_cost_per_quote']:.5f}" if p.get("blended_cost_per_quote") is not None else "—"
        sav_s = f"{p['cost_savings_vs_tier2_pct']:+.1f}%" if p.get("cost_savings_vs_tier2_pct") is not None else "—"
        lat_s = _fmt(p.get("blended_mean_latency_s"), 2)
        cap_s = _fmt(p.get("oracle_capture_ratio"), 3)
        ni_s = "YES" if p.get("non_inferior_vs_tier2") else "NO"
        lines.append(
            f"| `{p['tier1_id']}` -> `{p['tier2_id']}` | `{p['policy']}` | {tau_s} "
            f"| {_fmt(p['escalation_rate'], 3)} | {_fmt(p['blended_mpn_f1'])} "
            f"| {cost_s} | {sav_s} | {lat_s} | {cap_s} | {ni_s} |"
        )
    lines.append("")

    loocv_rows = [r for r in ch.get("loocv_summary", []) if r["tier2_id"] in ("G4-Native-PDF", "G5-Native-PDF")]
    if loocv_rows:
        lines.extend(
            [
                "### 12b. LOOCV Out-of-Sample Threshold Stability (`budget<=0.30`, `G4-Native-PDF` & `G5-Native-PDF`)",
                "",
                "| Tier-1 -> Tier-2 | Conf Uniq (SD) | Conf-Only LOOCV F1 (Esc, tau SD) | Hybrid-OR LOOCV F1 (Esc, tau SD) | In-Sample -> LOOCV Gap (Conf) |",
                "| --- | ---: | --- | --- | ---: |",
            ]
        )
        for r in loocv_rows:
            cs = r["tier1_conf_stats"]
            lc = r["confidence_only"]
            lh = r["hybrid_or"]
            if lc.get("skipped") or lh.get("skipped"):
                continue
            lines.append(
                f"| `{r['tier1_id']}` -> `{r['tier2_id']}` "
                f"| {cs['unique_conf_count']} ({_fmt(cs['conf_std'], 3)}) "
                f"| {_fmt(lc['loocv_blended_mpn_f1'])} ({_fmt(lc['loocv_escalation_rate'], 2)}, {lc['tau_std']:.3f}) "
                f"| {_fmt(lh['loocv_blended_mpn_f1'])} ({_fmt(lh['loocv_escalation_rate'], 2)}, {lh['tau_std']:.3f}) "
                f"| {lc['optimism_gap']:+.4f} |"
            )
        lines.append("")
    return lines


def generate_symposium_tables_md(summary: dict[str, Any]) -> str:
    """Render all locked symposium verification tables into Markdown."""
    contenders: list[dict[str, Any]] = summary["contenders"]
    tier_s = [r for r in contenders if r["split"] in ("tier_s_500", "tier_s_100")]
    tier_r_core = [r for r in contenders if r["split"] == "tier_r_35" and r["tier"] != "routing_sweep"]
    routing = [r for r in contenders if r["tier"] == "routing_sweep"]

    lines = [
        "# KU Spring 2027 Symposium — Verified Benchmark Tables",
        "",
        (
            f"Generated deterministically with `bootstrap_samples={summary['config']['bootstrap_samples']}`, "
            f"`seed={summary['config']['seed']}`."
        ),
        "",
    ]
    lines.extend(_leakage_section(summary["leakage_audit"]))
    lines.extend(_grouped_by_modality("## 2. Tier-S Leaderboards (Synthetic `n=500` & `n=100`)", tier_s))
    lines.extend(_grouped_by_modality("## 3. Tier-R Leaderboards (Real-World `n=35`, Core Contenders)", tier_r_core))
    if routing:
        lines.extend(_leaderboard_table("## 4. Production Routing Sweeps (Separated from Core Symposium)", routing))
    lines.extend(_executed_only_section(contenders))
    lines.extend(_max_tokens_section(summary["max_tokens_deltas"]))
    lines.extend(_paired_stats_section(summary["paired_comparisons"]))
    lines.extend(_wilson_section(contenders))
    lines.extend(_calibration_and_pr_section(contenders))
    lines.extend(_tara3_section(summary["tara3"]))
    if "guardrail_highlights" in summary:
        lines.extend(_guardrail_section(summary["guardrail_highlights"]))
    if "cascade_highlights" in summary:
        lines.extend(_cascade_section(summary["cascade_highlights"]))
    return "\n".join(lines).rstrip() + "\n"
