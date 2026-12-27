"""CLI entrypoint for KU Spring 2027 benchmark verification, stats, and figure pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.analysis.cascade_sim import run_cascade_simulation  # noqa: E402
from benchmarks.analysis.guardrail_sim import run_guardrail_simulation  # noqa: E402
from benchmarks.analysis.loader import (  # noqa: E402
    audit_train_test_leakage,
    load_deduplicated_predictions,
    load_jsonl,
    load_variance_subset_ids,
)
from benchmarks.analysis.metrics import (  # noqa: E402
    ContenderEvaluation,
    compute_max_tokens_deltas,
    evaluate_contender,
)
from benchmarks.analysis.registry import (  # noqa: E402
    CONTENDER_REGISTRY,
    HEADLINE_PAIRS,
    VARIANCE_SPECS,
    ContenderSpec,
    registry_key,
)
from benchmarks.analysis.reporting import generate_symposium_tables_md  # noqa: E402
from benchmarks.analysis.spot_checks import generate_spot_check_markdown  # noqa: E402
from benchmarks.analysis.stats import (  # noqa: E402
    bootstrap_mpn_f1_ci,
    compute_ece,
    compute_error_detection_auroc,
    compute_tara3,
    exact_mcnemar,
    mcnemar_pair_counts,
    paired_bootstrap_mpn_f1,
    paired_permutation_test,
    wilson_ci,
)


def _load_manifests(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    train = load_jsonl(repo_root / "benchmarks/data/train/manifest.jsonl")
    test_500 = load_jsonl(repo_root / "benchmarks/data/test/manifest.jsonl")
    subset_ids = load_variance_subset_ids(repo_root / "benchmarks/data/variance_subset_ids.json")
    test_by_id = {rec["quote_id"]: rec for rec in test_500}
    test_100 = [test_by_id[qid] for qid in subset_ids if qid in test_by_id]
    real_35 = load_jsonl(repo_root / "benchmarks/data/real_world/manifest.jsonl")
    return train, {
        "tier_s_500": test_500,
        "tier_s_100": test_100,
        "tier_r_35": real_35,
    }


def _enrich_eval(
    ev: ContenderEvaluation,
    n_boot: int,
    seed: int,
) -> None:
    all_conf_pairs = [pair for qs in ev.quote_scores for pair in qs.conf_pairs]
    ece_info = compute_ece(all_conf_pairs, n_bins=10)
    ece_info["error_detection_auroc"] = compute_error_detection_auroc(all_conf_pairs)
    ev.calibration = ece_info
    ev.bootstrap_mpn_ci = bootstrap_mpn_f1_ci(ev.quote_scores, n_boot=n_boot, seed=seed)

    total = len(ev.quote_scores)
    hyb_ok = sum(1 for qs in ev.quote_scores if qs.hybrid_valid)
    blank_n = sum(1 for qs in ev.quote_scores if qs.blank_pr)
    halluc_n = sum(1 for qs in ev.quote_scores if qs.pr_hallucination)
    freight_n = sum(1 for qs in ev.quote_scores if qs.freight)
    leak_n = sum(1 for qs in ev.quote_scores if qs.freight_leakage)
    ev.wilson_cis = {
        "post_hybrid_validity_rate": wilson_ci(hyb_ok, total),
        "pr_hallucination_rate": wilson_ci(halluc_n, blank_n),
        "freight_tax_leakage_rate": wilson_ci(leak_n, freight_n),
    }


def _eval_registry(
    repo_root: Path,
    manifests: dict[str, list[dict[str, Any]]],
    n_boot: int,
    seed: int,
) -> tuple[dict[str, ContenderEvaluation], dict[str, dict[str, dict[str, Any]]], list[str]]:
    evals: dict[str, ContenderEvaluation] = {}
    pred_maps: dict[str, dict[str, dict[str, Any]]] = {}
    warnings: list[str] = []

    for idx, spec in enumerate(CONTENDER_REGISTRY):
        pred_path = repo_root / spec.path
        if not pred_path.exists():
            msg = f"Skipping missing prediction file for {registry_key(spec)}: {spec.path}"
            print(f"[warn] {msg}", file=sys.stderr)
            warnings.append(msg)
            continue
        manifest = manifests[spec.split]
        manifest_ids = [rec["quote_id"] for rec in manifest]
        load_res = load_deduplicated_predictions(pred_path, manifest_ids, max_tokens=spec.max_tokens)
        ev = evaluate_contender(spec, manifest, load_res)
        _enrich_eval(ev, n_boot=n_boot, seed=seed + idx)
        key = registry_key(spec)
        evals[key] = ev
        pred_maps[key] = load_res.pred_by_id

    return evals, pred_maps, warnings


def _compute_paired_comparisons(
    evals: dict[str, ContenderEvaluation],
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for idx, pair in enumerate(HEADLINE_PAIRS):
        ev_a = evals.get(pair.key_a)
        ev_b = evals.get(pair.key_b)
        if ev_a is None or ev_b is None:
            results.append(
                {
                    "pair_id": pair.pair_id,
                    "label": pair.label,
                    "skipped": True,
                    "reason": "missing contender",
                }
            )
            continue
        scores_a = ev_a.quote_scores
        scores_b = ev_b.quote_scores
        b_cnt, c_cnt = mcnemar_pair_counts(scores_a, scores_b)
        results.append(
            {
                "pair_id": pair.pair_id,
                "split_group": pair.split_group,
                "label": pair.label,
                "contender_a": pair.contender_a,
                "contender_b": pair.contender_b,
                "skipped": False,
                "bootstrap": paired_bootstrap_mpn_f1(
                    scores_a, scores_b, n_boot=n_boot, seed=seed + 100 + idx
                ),
                "mcnemar": exact_mcnemar(b_cnt, c_cnt),
                "permutation": paired_permutation_test(
                    [s.mpn_f1 for s in scores_a],
                    [s.mpn_f1 for s in scores_b],
                    n_perm=n_boot,
                    seed=seed + 200 + idx,
                ),
            }
        )
    return results


def _compute_tara3_audits(
    repo_root: Path,
    manifests: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for vspec in VARIANCE_SPECS:
        paths = [repo_root / p for p in vspec.paths]
        missing = [str(p.relative_to(repo_root)) for p in paths if not p.exists()]
        if missing:
            msg = f"Skipping TARa@3 for {vspec.split}:{vspec.contender_id}; missing {missing}"
            print(f"[warn] {msg}", file=sys.stderr)
            warnings.append(msg)
            rows.append(
                {
                    "contender_id": vspec.contender_id,
                    "label": vspec.label,
                    "split": vspec.split,
                    "tier": vspec.tier,
                    "modality": vspec.modality,
                    "max_tokens": vspec.max_tokens,
                    "skipped": True,
                    "reason": f"missing {len(missing)} pass(es)",
                }
            )
            continue
        manifest = manifests[vspec.split]
        manifest_ids = [rec["quote_id"] for rec in manifest]
        pass_scores = []
        for pass_idx, path in enumerate(paths, start=1):
            dummy = ContenderSpec(
                f"{vspec.contender_id}_p{pass_idx}",
                vspec.label,
                vspec.tier,
                vspec.split,
                vspec.modality,
                vspec.max_tokens,
                str(path.relative_to(repo_root)),
            )
            load_res = load_deduplicated_predictions(path, manifest_ids, max_tokens=vspec.max_tokens)
            pass_scores.append(evaluate_contender(dummy, manifest, load_res).quote_scores)
        tara = compute_tara3(pass_scores)
        rows.append(
            {
                "contender_id": vspec.contender_id,
                "label": vspec.label,
                "split": vspec.split,
                "tier": vspec.tier,
                "modality": vspec.modality,
                "max_tokens": vspec.max_tokens,
                "skipped": False,
                **tara,
            }
        )
    return rows, warnings


def _serialize_eval(ev: ContenderEvaluation) -> dict[str, Any]:
    return {
        "contender_id": ev.spec.contender_id,
        "label": ev.spec.label,
        "tier": ev.spec.tier,
        "split": ev.spec.split,
        "modality": ev.spec.modality,
        "max_tokens": ev.spec.max_tokens,
        "path": ev.spec.path,
        "integrity": ev.integrity,
        "overall": ev.overall,
        "by_archetype": ev.by_archetype,
        "executed_only": ev.executed_only,
        "non_multipage": ev.non_multipage,
        "two_way_pr": ev.two_way_pr,
        "calibration": ev.calibration,
        "bootstrap_mpn_ci": ev.bootstrap_mpn_ci,
        "wilson_cis": ev.wilson_cis,
    }


def _compact_frontier_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k != "by_archetype"} for row in rows]


def _build_guardrail_highlights(guardrail: dict[str, Any]) -> dict[str, Any]:
    halluc_rows = [
        r
        for r in guardrail["contenders"]
        if r["split"] == "tier_r_35"
        and r["guardrail_a_modes"]["alnum_norm"]["before"]["n4_hallucination_quotes"] > 0
    ]
    halluc_rows.sort(
        key=lambda r: r["guardrail_a_modes"]["alnum_norm"]["before"]["n4_hallucination_rate"],
        reverse=True,
    )
    return {
        "config": guardrail["config"],
        "hallucinating_tier_r": halluc_rows,
        "structural_summary_tier_r": [
            {
                "contender_id": r["contender_id"],
                "tier": r["tier"],
                "unverifiable_scan_quotes": r["unverifiable_scan_quotes"],
                **r["guardrail_b_structural"],
            }
            for r in guardrail["contenders"]
            if r["split"] == "tier_r_35"
        ],
        "e_vs_b_forensics": guardrail["e_vs_b_forensics"],
    }


def _build_cascade_highlights(cascade: dict[str, Any]) -> dict[str, Any]:
    loocv_rows = [
        {
            "tier1_id": p["tier1_id"],
            "tier2_id": p["tier2_id"],
            "tier1_mpn_f1": p["tier1_mpn_f1"],
            "tier2_mpn_f1": p["tier2_mpn_f1"],
            "oracle_mpn_f1": p["oracle_mpn_f1"],
            "tier1_conf_stats": p["tier1_conf_stats"],
            "confidence_only": p["loocv"]["confidence_only"],
            "hybrid_or": p["loocv"]["hybrid_or"],
        }
        for p in cascade["pairs"]
    ]
    return {
        "config": cascade["config"],
        "skipped": cascade["skipped"],
        "cost_profiles": cascade.get("cost_profiles", {}),
        "pareto_frontier_cost": _compact_frontier_rows(cascade["pareto_frontier_cost"]),
        "pareto_frontier_latency": _compact_frontier_rows(cascade["pareto_frontier_latency"]),
        "oracle_frontier_cost": _compact_frontier_rows(cascade["oracle_frontier_cost"]),
        "loocv_summary": loocv_rows,
    }


def _invoke_figures(
    summary_path: Path,
    output_dir: Path,
    guardrail_path: Path,
    cascade_path: Path,
) -> None:
    renderer = Path(__file__).resolve().parent / "analysis" / "render_figures.py"
    cmd = [
        "uv",
        "run",
        "--with",
        "matplotlib",
        "python",
        str(renderer),
        "--summary",
        str(summary_path),
        "--output-dir",
        str(output_dir),
        "--guardrail-json",
        str(guardrail_path),
        "--cascade-json",
        str(cascade_path),
    ]
    subprocess.run(cmd, check=True)


def run_pipeline(
    repo_root: Path,
    output_dir: Path,
    *,
    bootstrap_samples: int = 10000,
    seed: int = 2027,
    no_figures: bool = False,
) -> dict[str, Any]:
    """Execute full verification, statistics, simulation, reporting, and figure pipeline."""
    train_manifest, manifests = _load_manifests(repo_root)
    leakage = audit_train_test_leakage(train_manifest, manifests["tier_s_500"])
    evals, pred_maps, eval_warnings = _eval_registry(
        repo_root, manifests, n_boot=bootstrap_samples, seed=seed
    )
    tara3, tara_warnings = _compute_tara3_audits(repo_root, manifests)
    paired = _compute_paired_comparisons(evals, n_boot=bootstrap_samples, seed=seed)
    max_tok_deltas = compute_max_tokens_deltas(evals)
    guardrail, tier_r_flags = run_guardrail_simulation(
        repo_root, manifests, evals, pred_maps, n_boot=bootstrap_samples, seed=seed
    )
    cascade = run_cascade_simulation(
        evals, pred_maps, tier_r_flags, n_boot=bootstrap_samples, seed=seed
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    guardrail_path = output_dir / "guardrail_counterfactual.json"
    cascade_path = output_dir / "cascade_routing_simulation.json"
    guardrail_path.write_text(
        json.dumps(guardrail, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    cascade_path.write_text(
        json.dumps(cascade, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    summary: dict[str, Any] = {
        "config": {
            "bootstrap_samples": bootstrap_samples,
            "seed": seed,
            "no_figures": no_figures,
        },
        "warnings": eval_warnings + tara_warnings,
        "leakage_audit": leakage,
        "contenders": [_serialize_eval(ev) for ev in evals.values()],
        "max_tokens_deltas": max_tok_deltas,
        "paired_comparisons": paired,
        "tara3": tara3,
        "guardrail_highlights": _build_guardrail_highlights(guardrail),
        "cascade_highlights": _build_cascade_highlights(cascade),
    }

    summary_path = output_dir / "audit_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output_dir / "symposium_tables.md").write_text(
        generate_symposium_tables_md(summary), encoding="utf-8"
    )
    (output_dir / "spot_check_samples.md").write_text(
        generate_spot_check_markdown(evals), encoding="utf-8"
    )

    if not no_figures:
        _invoke_figures(summary_path, output_dir, guardrail_path, cascade_path)

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run KU Spring 2027 benchmark verification, stats, and figure pipeline."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/runs/analysis"),
        help="Output directory for audit_summary.json, Markdown tables, spot checks, and figures.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root directory containing benchmarks/data and benchmarks/runs.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10000,
        help="Number of bootstrap resamples and permutation shuffles (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Deterministic RNG seed (default: 2027).",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip matplotlib PNG/SVG figure generation via uv.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run_pipeline(
        args.repo_root.resolve(),
        args.output_dir.resolve(),
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        no_figures=args.no_figures,
    )
    status = "PASS" if summary["leakage_audit"]["passed"] else "FAIL"
    print(
        f"Completed analysis: contenders={len(summary['contenders'])}, "
        f"leakage={status}, warnings={len(summary['warnings'])}, "
        f"output={args.output_dir}"
    )


if __name__ == "__main__":
    main()
