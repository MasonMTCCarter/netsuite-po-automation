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
        "| Split | ID | Quotes | Exact 3-Pass Identical (`TARa@3`) | MPN F1 Mean ± SD (Spread) | Scanned MPN F1 Mean ± SD (Spread) |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for row in tara3_rows:
        if row.get("skipped"):
            lines.append(f"| `{row['split']}` | `{row['contender_id']}` | — | skipped ({row['reason']}) | — | — |")
            continue
        lines.append(
            f"| `{row['split']}` | `{row['contender_id']}` | {row['total_quotes']} "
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
    return "\n".join(lines).rstrip() + "\n"
