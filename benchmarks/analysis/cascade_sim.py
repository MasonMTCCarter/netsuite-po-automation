"""Issue #3: Offline two-stage cascade router simulation, oracle bounds, and LOOCV stability."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

import numpy as np

from benchmarks.analysis.guardrail_sim import QuoteGuardrailFlags
from benchmarks.analysis.loader import extract_usage_cost
from benchmarks.analysis.metrics import ContenderEvaluation, QuoteScore
from benchmarks.analysis.stats import _micro_f1_vec
from benchmarks.evaluate import _f1_score, _safe_div

TIER1_IDS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "G3",
    "OR-DeepSeek-V4.1-Flash-Text",
    "OR-Mistral-5-Flash-Vision",
    "OR-Haiku-5.5-NativePDF",
    "OR-Llama4-Maverick-Vision",
    "B",
)

TIER2_IDS: tuple[str, ...] = (
    "G4-Native-PDF",
    "G5-Native-PDF",
    "G7",
    "G8",
    "G9",
)

CONFIDENCE_TAUS: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90, 0.95, 0.99)
HYBRID_TAUS: tuple[float, ...] = (0.85, 0.90, 0.95)
LOOCV_CONF_GRID: tuple[float, ...] = (0.0, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99)
LOOCV_BUDGET = 0.30
NON_INFERIORITY_MARGIN = -0.02

_ZERO_COST_SOURCES: dict[str, str] = {
    "gemini-3.1-flash-lite": "free_tier",
    "G3": "free_tier",
    "B": "local_gpu",
}


@dataclass(frozen=True)
class ModelCostProfile:
    """Verified per-quote USD cost vector plus provenance tag."""

    cost_source: str
    per_quote_usd: tuple[float | None, ...]
    mean_usd: float | None
    total_usd: float | None


def build_cost_profile(
    contender_id: str,
    quote_ids: list[str],
    pred_by_id: dict[str, dict[str, Any]],
) -> ModelCostProfile:
    """Build exact per-quote USD cost profile without fabricating unlogged pricing."""
    if contender_id in _ZERO_COST_SOURCES:
        zeros = tuple(0.0 for _ in quote_ids)
        return ModelCostProfile(_ZERO_COST_SOURCES[contender_id], zeros, 0.0, 0.0)
    costs = [extract_usage_cost(pred_by_id[qid]) if qid in pred_by_id else None for qid in quote_ids]
    if quote_ids and all(c is not None for c in costs):
        vals = [float(c) for c in costs if c is not None]
        return ModelCostProfile(
            "logged_usage_cost",
            tuple(vals),
            round(float(sum(vals) / len(vals)), 8),
            round(float(sum(vals)), 6),
        )
    return ModelCostProfile("unavailable", tuple(costs), None, None)


def _compute_conf_stats(flags_list: list[QuoteGuardrailFlags], ev: ContenderEvaluation) -> dict[str, Any]:
    all_item_confs = [float(c) for qs in ev.quote_scores for c, _ in qs.conf_pairs]
    quote_mins = [qf.min_confidence for qf in flags_list]
    if not all_item_confs:
        return {
            "unique_conf_count": 0,
            "conf_min": None,
            "conf_p10": None,
            "conf_median": None,
            "conf_max": None,
            "conf_std": None,
            "is_zero_variance": True,
            "quote_min_conf_unique": len({round(v, 4) for v in quote_mins}),
        }
    arr = np.asarray(all_item_confs, dtype=np.float64)
    ddof = 1 if len(arr) > 1 else 0
    std = float(np.std(arr, ddof=ddof))
    return {
        "unique_conf_count": len({round(v, 4) for v in all_item_confs}),
        "conf_min": round(float(np.min(arr)), 4),
        "conf_p10": round(float(np.percentile(arr, 10)), 4),
        "conf_median": round(float(np.median(arr)), 4),
        "conf_max": round(float(np.max(arr)), 4),
        "conf_std": round(std, 4),
        "is_zero_variance": std < 1e-9,
        "quote_min_conf_unique": len({round(v, 4) for v in quote_mins}),
    }


def _escalation_mask_confidence(flags: list[QuoteGuardrailFlags], tau: float) -> list[bool]:
    return [qf.min_confidence < tau for qf in flags]


def _escalation_mask_structural(flags: list[QuoteGuardrailFlags]) -> list[bool]:
    return [qf.any_flag for qf in flags]


def _escalation_mask_arch_plus_struct(
    flags: list[QuoteGuardrailFlags], scores: list[QuoteScore]
) -> list[bool]:
    return [(qs.archetype == "scanned_pdf") or qf.any_flag for qs, qf in zip(scores, flags, strict=True)]


def _escalation_mask_hybrid_or(flags: list[QuoteGuardrailFlags], tau: float) -> list[bool]:
    return [qf.any_flag or (qf.min_confidence < tau) for qf in flags]


def compute_oracle_mask(
    t1_scores: list[QuoteScore],
    t2_scores: list[QuoteScore],
) -> list[bool]:
    """Clairvoyant mask maximizing exact micro-averaged MPN F1 via Dinkelbach iteration."""
    if not t1_scores:
        return []
    mpn = "Manufacturer Part Number"
    lam = 0.0
    mask = [False] * len(t1_scores)
    for _ in range(16):
        new_mask: list[bool] = []
        tp_sum = 0.0
        den_sum = 0.0
        for s1, s2 in zip(t1_scores, t2_scores, strict=True):
            gain1 = s1.field_tp[mpn] - 0.5 * lam * (s1.field_pred[mpn] + s1.field_gt[mpn])
            gain2 = s2.field_tp[mpn] - 0.5 * lam * (s2.field_pred[mpn] + s2.field_gt[mpn])
            pick_t2 = gain2 > gain1 + 1e-12
            new_mask.append(pick_t2)
            chosen = s2 if pick_t2 else s1
            tp_sum += chosen.field_tp[mpn]
            den_sum += chosen.field_pred[mpn] + chosen.field_gt[mpn]
        new_lam = _safe_div(2.0 * tp_sum, den_sum)
        if new_mask == mask and abs(new_lam - lam) <= 1e-12:
            break
        mask = new_mask
        lam = new_lam
    return mask


def _quote_level_oracle_mpn_f1(t1_scores: list[QuoteScore], t2_scores: list[QuoteScore]) -> float:
    mask = [s2.mpn_f1 > s1.mpn_f1 + 1e-12 for s1, s2 in zip(t1_scores, t2_scores, strict=True)]
    blended = [s2 if esc else s1 for s1, s2, esc in zip(t1_scores, t2_scores, mask, strict=True)]
    return round(_micro_field_f1(blended, "Manufacturer Part Number"), 4)


def _micro_field_f1(scores: list[QuoteScore], field_name: str) -> float:
    tp = sum(s.field_tp[field_name] for s in scores)
    pr = sum(s.field_pred[field_name] for s in scores)
    gt = sum(s.field_gt[field_name] for s in scores)
    return _f1_score(_safe_div(tp, pr), _safe_div(tp, gt))


def _micro_ship_f1(scores: list[QuoteScore]) -> float:
    tp = sum(s.ship_tp for s in scores)
    fp = sum(s.ship_fp for s in scores)
    fn = sum(s.ship_fn for s in scores)
    return _f1_score(_safe_div(tp, tp + fp), _safe_div(tp, tp + fn))


def _blended_latency_stats(
    t1_scores: list[QuoteScore],
    t2_scores: list[QuoteScore],
    mask: list[bool],
) -> tuple[float | None, float | None, int]:
    lats: list[float] = []
    missing = 0
    for s1, s2, esc in zip(t1_scores, t2_scores, mask, strict=True):
        if s1.latency_s is None or (esc and s2.latency_s is None):
            missing += 1
            continue
        lats.append(s1.latency_s + (s2.latency_s if esc and s2.latency_s is not None else 0.0))
    if not lats:
        return None, None, missing
    return round(float(statistics.fmean(lats)), 4), round(float(statistics.median(lats)), 4), missing


def _blended_cost_stats(
    cost1: ModelCostProfile,
    cost2: ModelCostProfile,
    mask: list[bool],
) -> tuple[float | None, float | None]:
    if cost1.mean_usd is None or cost2.mean_usd is None:
        return None, None
    total = 0.0
    for c1, c2, esc in zip(cost1.per_quote_usd, cost2.per_quote_usd, mask, strict=True):
        if c1 is None or (esc and c2 is None):
            return None, None
        total += c1 + (c2 if esc and c2 is not None else 0.0)
    blended_mean = total / len(mask) if mask else 0.0
    savings = (1.0 - (blended_mean / cost2.mean_usd)) * 100.0 if cost2.mean_usd > 0 else None
    return round(blended_mean, 8), (round(savings, 2) if savings is not None else None)


def _paired_mpn_delta_ci(
    scores_a: list[QuoteScore],
    scores_b: list[QuoteScore],
    boot_idx: np.ndarray,
) -> dict[str, float]:
    mpn = "Manufacturer Part Number"
    tp_a = np.array([s.field_tp[mpn] for s in scores_a], dtype=np.float64)
    pr_a = np.array([s.field_pred[mpn] for s in scores_a], dtype=np.float64)
    gt_a = np.array([s.field_gt[mpn] for s in scores_a], dtype=np.float64)
    tp_b = np.array([s.field_tp[mpn] for s in scores_b], dtype=np.float64)
    pr_b = np.array([s.field_pred[mpn] for s in scores_b], dtype=np.float64)
    gt_b = np.array([s.field_gt[mpn] for s in scores_b], dtype=np.float64)

    f1_a = _f1_score(_safe_div(float(tp_a.sum()), float(pr_a.sum())), _safe_div(float(tp_a.sum()), float(gt_a.sum())))
    f1_b = _f1_score(_safe_div(float(tp_b.sum()), float(pr_b.sum())), _safe_div(float(tp_b.sum()), float(gt_b.sum())))
    deltas = _micro_f1_vec(
        tp_a[boot_idx].sum(axis=1), pr_a[boot_idx].sum(axis=1), gt_a[boot_idx].sum(axis=1)
    ) - _micro_f1_vec(
        tp_b[boot_idx].sum(axis=1), pr_b[boot_idx].sum(axis=1), gt_b[boot_idx].sum(axis=1)
    )
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": round(float(f1_a - f1_b), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
    }


def _archetype_breakdown(
    t1_scores: list[QuoteScore],
    blended_scores: list[QuoteScore],
    mask: list[bool],
) -> dict[str, dict[str, Any]]:
    archs = sorted({s.archetype for s in t1_scores})
    out: dict[str, dict[str, Any]] = {}
    for arch in archs:
        idx = [i for i, s in enumerate(t1_scores) if s.archetype == arch]
        esc_cnt = sum(1 for i in idx if mask[i])
        f1_t1 = _micro_field_f1([t1_scores[i] for i in idx], "Manufacturer Part Number")
        f1_bl = _micro_field_f1([blended_scores[i] for i in idx], "Manufacturer Part Number")
        out[arch] = {
            "n_quotes": len(idx),
            "escalated_quotes": esc_cnt,
            "escalation_rate": round(_safe_div(esc_cnt, len(idx)), 4),
            "t1_mpn_f1": round(f1_t1, 4),
            "blended_mpn_f1": round(f1_bl, 4),
            "lift_mpn_f1": round(f1_bl - f1_t1, 4),
        }
    return out


def evaluate_policy_point(
    policy: str,
    tau: float | None,
    mask: list[bool],
    *,
    t1_id: str,
    t2_id: str,
    t1_scores: list[QuoteScore],
    t2_scores: list[QuoteScore],
    cost1: ModelCostProfile,
    cost2: ModelCostProfile,
    oracle_mpn_f1: float,
    boot_idx: np.ndarray,
) -> dict[str, Any]:
    """Compute full accuracy, bootstrap CI, non-inferiority, cost, and latency metrics."""
    n = len(t1_scores)
    blended = [s2 if esc else s1 for s1, s2, esc in zip(t1_scores, t2_scores, mask, strict=True)]
    esc_count = sum(mask)
    esc_rate = _safe_div(esc_count, n)
    t1_f1 = _micro_field_f1(t1_scores, "Manufacturer Part Number")
    bl_f1 = _micro_field_f1(blended, "Manufacturer Part Number")
    d_t1 = _paired_mpn_delta_ci(blended, t1_scores, boot_idx)
    d_t2 = _paired_mpn_delta_ci(blended, t2_scores, boot_idx)
    oracle_gain = oracle_mpn_f1 - t1_f1
    capture = (
        round((bl_f1 - t1_f1) / oracle_gain, 4) if oracle_gain > 1e-12 else None
    )
    bl_cost, savings_pct = _blended_cost_stats(cost1, cost2, mask)
    lat_mean, lat_med, lat_missing = _blended_latency_stats(t1_scores, t2_scores, mask)

    return {
        "tier1_id": t1_id,
        "tier2_id": t2_id,
        "policy": policy,
        "tau": tau,
        "escalated_quotes": esc_count,
        "total_quotes": n,
        "escalation_rate": round(esc_rate, 4),
        "tier2_call_savings_pct": round((1.0 - esc_rate) * 100.0, 2),
        "blended_mpn_f1": round(bl_f1, 4),
        "blended_mpn_em": round(_safe_div(sum(1 for s in blended if s.mpn_em), n), 4),
        "blended_pr_f1": round(_micro_field_f1(blended, "PR #"), 4),
        "blended_shipping_f1": round(_micro_ship_f1(blended), 4),
        "delta_vs_tier1_mpn_f1": d_t1,
        "delta_vs_tier2_mpn_f1": d_t2,
        "non_inferior_vs_tier2": bool(d_t2["ci_low"] >= NON_INFERIORITY_MARGIN),
        "oracle_capture_ratio": capture,
        "blended_cost_per_quote": bl_cost,
        "cost_savings_vs_tier2_pct": savings_pct,
        "blended_mean_latency_s": lat_mean,
        "blended_median_latency_s": lat_med,
        "latency_missing_quotes": lat_missing,
        "by_archetype": _archetype_breakdown(t1_scores, blended, mask),
    }


def _select_best_tau_on_indices(
    train_idx: list[int],
    tau_grid: tuple[float, ...],
    mask_fn: Any,
    t1_scores: list[QuoteScore],
    t2_scores: list[QuoteScore],
    budget: float,
) -> tuple[float, bool]:
    candidates: list[tuple[float, float, float, bool]] = []
    for tau in tau_grid:
        full_mask = mask_fn(tau)
        esc_rate = _safe_div(sum(1 for i in train_idx if full_mask[i]), len(train_idx))
        sub_blended = [t2_scores[i] if full_mask[i] else t1_scores[i] for i in train_idx]
        f1 = _micro_field_f1(sub_blended, "Manufacturer Part Number")
        candidates.append((tau, esc_rate, f1, esc_rate <= budget + 1e-12))

    feasible = [c for c in candidates if c[3]]
    if feasible:
        best = max(feasible, key=lambda c: (c[2], -c[1], -c[0]))
        return best[0], True
    min_esc = min(c[1] for c in candidates)
    fallback = [c for c in candidates if abs(c[1] - min_esc) <= 1e-12]
    best = max(fallback, key=lambda c: (c[2], -c[0]))
    return best[0], False


def run_loocv_for_pair(
    policy: str,
    tau_grid: tuple[float, ...],
    mask_by_tau: dict[float, list[bool]],
    *,
    t1_scores: list[QuoteScore],
    t2_scores: list[QuoteScore],
    cost1: ModelCostProfile,
    cost2: ModelCostProfile,
    budget: float = LOOCV_BUDGET,
) -> dict[str, Any]:
    """Run leakage-free leave-one-out threshold selection and evaluation across all quotes."""
    n = len(t1_scores)
    if n < 2:
        return {"policy": policy, "skipped": True, "reason": "need >= 2 quotes"}

    def _get_mask(tau: float) -> list[bool]:
        return mask_by_tau[tau]

    held_out_mask: list[bool] = []
    selected_taus: list[float] = []
    infeasible_folds = 0
    for i in range(n):
        train_idx = [j for j in range(n) if j != i]
        tau_i, feasible = _select_best_tau_on_indices(
            train_idx, tau_grid, _get_mask, t1_scores, t2_scores, budget
        )
        if not feasible:
            infeasible_folds += 1
        selected_taus.append(tau_i)
        held_out_mask.append(mask_by_tau[tau_i][i])

    blended = [s2 if esc else s1 for s1, s2, esc in zip(t1_scores, t2_scores, held_out_mask, strict=True)]
    t1_f1 = _micro_field_f1(t1_scores, "Manufacturer Part Number")
    loocv_f1 = _micro_field_f1(blended, "Manufacturer Part Number")
    in_sample_tau, _ = _select_best_tau_on_indices(
        list(range(n)), tau_grid, _get_mask, t1_scores, t2_scores, budget
    )
    is_mask = mask_by_tau[in_sample_tau]
    in_sample_f1 = _micro_field_f1(
        [s2 if esc else s1 for s1, s2, esc in zip(t1_scores, t2_scores, is_mask, strict=True)],
        "Manufacturer Part Number",
    )
    tau_arr = np.asarray(selected_taus, dtype=np.float64)
    tau_hist: dict[str, int] = {}
    for t_val in selected_taus:
        key = f"{t_val:.2f}"
        tau_hist[key] = tau_hist.get(key, 0) + 1
    bl_cost, savings_pct = _blended_cost_stats(cost1, cost2, held_out_mask)

    return {
        "policy": policy,
        "skipped": False,
        "budget": budget,
        "tau_grid": list(tau_grid),
        "loocv_escalation_rate": round(_safe_div(sum(held_out_mask), n), 4),
        "loocv_blended_mpn_f1": round(loocv_f1, 4),
        "loocv_delta_vs_tier1_mpn_f1": round(loocv_f1 - t1_f1, 4),
        "in_sample_best_tau": in_sample_tau,
        "in_sample_best_mpn_f1": round(in_sample_f1, 4),
        "optimism_gap": round(in_sample_f1 - loocv_f1, 4),
        "loocv_blended_cost_per_quote": bl_cost,
        "loocv_cost_savings_vs_tier2_pct": savings_pct,
        "tau_mean": round(float(np.mean(tau_arr)), 4),
        "tau_std": round(float(np.std(tau_arr, ddof=1)), 4),
        "tau_min": round(float(np.min(tau_arr)), 4),
        "tau_max": round(float(np.max(tau_arr)), 4),
        "unique_taus_selected": len(tau_hist),
        "selected_tau_histogram": dict(sorted(tau_hist.items())),
        "budget_infeasible_folds": infeasible_folds,
    }


def extract_pareto_frontier(
    points: list[dict[str, Any]],
    *,
    x_key: str,
    y_key: str = "blended_mpn_f1",
) -> list[dict[str, Any]]:
    """Return non-dominated points minimizing x_key and maximizing y_key."""
    valid = [p for p in points if p.get(x_key) is not None and p.get(y_key) is not None]
    frontier: list[dict[str, Any]] = []
    for p in valid:
        px, py = float(p[x_key]), float(p[y_key])
        dominated = any(
            (float(q[x_key]) <= px + 1e-12 and float(q[y_key]) >= py - 1e-12)
            and (float(q[x_key]) < px - 1e-12 or float(q[y_key]) > py + 1e-12)
            for q in valid
        )
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda r: (float(r[x_key]), -float(r[y_key]), str(r["tier1_id"]), str(r["tier2_id"])))
    return frontier


def _simulate_single_pair(
    t1_id: str,
    t2_id: str,
    t1_ev: ContenderEvaluation,
    t2_ev: ContenderEvaluation,
    t1_flags: list[QuoteGuardrailFlags],
    cost1: ModelCostProfile,
    cost2: ModelCostProfile,
    boot_idx: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t1_scores = t1_ev.quote_scores
    t2_scores = t2_ev.quote_scores
    o_mask = compute_oracle_mask(t1_scores, t2_scores)
    oracle_f1 = _micro_field_f1(
        [s2 if esc else s1 for s1, s2, esc in zip(t1_scores, t2_scores, o_mask, strict=True)],
        "Manufacturer Part Number",
    )

    def _eval(policy: str, tau: float | None, mask: list[bool]) -> dict[str, Any]:
        return evaluate_policy_point(
            policy,
            tau,
            mask,
            t1_id=t1_id,
            t2_id=t2_id,
            t1_scores=t1_scores,
            t2_scores=t2_scores,
            cost1=cost1,
            cost2=cost2,
            oracle_mpn_f1=oracle_f1,
            boot_idx=boot_idx,
        )

    points: list[dict[str, Any]] = []
    conf_masks = {tau: _escalation_mask_confidence(t1_flags, tau) for tau in LOOCV_CONF_GRID}
    hyb_masks = {tau: _escalation_mask_hybrid_or(t1_flags, tau) for tau in HYBRID_TAUS}

    for tau in CONFIDENCE_TAUS:
        points.append(_eval("confidence_only", tau, conf_masks[tau]))
    points.append(_eval("structural_guardrail", None, _escalation_mask_structural(t1_flags)))
    points.append(_eval("archetype_plus_structural", None, _escalation_mask_arch_plus_struct(t1_flags, t1_scores)))
    for tau in HYBRID_TAUS:
        points.append(_eval("hybrid_or", tau, hyb_masks[tau]))
    oracle_pt = _eval("oracle_upper_bound", None, o_mask)
    oracle_pt["quote_level_oracle_mpn_f1"] = _quote_level_oracle_mpn_f1(t1_scores, t2_scores)
    points.append(oracle_pt)

    baseline_t1 = _eval("baseline_tier1_only", 0.0, [False] * len(t1_scores))
    baseline_t2 = _eval("baseline_tier2_only", 1.01, [True] * len(t1_scores))
    t2_lats = [s.latency_s for s in t2_scores if s.latency_s is not None]
    standalone_t2 = {
        "tier1_id": "NONE",
        "tier2_id": t2_id,
        "policy": "standalone_tier2",
        "tau": None,
        "escalated_quotes": len(t2_scores),
        "total_quotes": len(t2_scores),
        "escalation_rate": 1.0,
        "tier2_call_savings_pct": 0.0,
        "blended_mpn_f1": baseline_t2["blended_mpn_f1"],
        "blended_mpn_em": baseline_t2["blended_mpn_em"],
        "blended_pr_f1": baseline_t2["blended_pr_f1"],
        "blended_shipping_f1": baseline_t2["blended_shipping_f1"],
        "non_inferior_vs_tier2": True,
        "oracle_capture_ratio": None,
        "blended_cost_per_quote": cost2.mean_usd,
        "cost_savings_vs_tier2_pct": 0.0 if cost2.mean_usd is not None else None,
        "blended_mean_latency_s": round(float(statistics.fmean(t2_lats)), 4) if t2_lats else None,
        "blended_median_latency_s": round(float(statistics.median(t2_lats)), 4) if t2_lats else None,
    }

    loocv_conf = run_loocv_for_pair(
        "confidence_only",
        LOOCV_CONF_GRID,
        conf_masks,
        t1_scores=t1_scores,
        t2_scores=t2_scores,
        cost1=cost1,
        cost2=cost2,
    )
    loocv_hyb = run_loocv_for_pair(
        "hybrid_or",
        HYBRID_TAUS,
        hyb_masks,
        t1_scores=t1_scores,
        t2_scores=t2_scores,
        cost1=cost1,
        cost2=cost2,
    )

    pair_bundle = {
        "tier1_id": t1_id,
        "tier2_id": t2_id,
        "tier1_cost_source": cost1.cost_source,
        "tier2_cost_source": cost2.cost_source,
        "tier1_mean_cost_usd": cost1.mean_usd,
        "tier2_mean_cost_usd": cost2.mean_usd,
        "tier1_mpn_f1": baseline_t1["blended_mpn_f1"],
        "tier2_mpn_f1": baseline_t2["blended_mpn_f1"],
        "oracle_mpn_f1": round(oracle_f1, 4),
        "tier1_conf_stats": _compute_conf_stats(t1_flags, t1_ev),
        "tier2_executed_quotes": t2_ev.integrity["executed_ok"],
        "tier2_missing_quotes": t2_ev.integrity["missing_quotes"],
        "baseline_tier1_only": baseline_t1,
        "baseline_tier2_only": baseline_t2,
        "standalone_tier2": standalone_t2,
        "policies": points,
        "loocv": {
            "confidence_only": loocv_conf,
            "hybrid_or": loocv_hyb,
        },
    }
    deployable = [baseline_t1, standalone_t2] + [
        p for p in points if p["policy"] != "oracle_upper_bound"
    ]
    return pair_bundle, deployable


def run_cascade_simulation(
    evals: dict[str, ContenderEvaluation],
    pred_maps: dict[str, dict[str, dict[str, Any]]],
    tier_r_flags: dict[str, dict[str, QuoteGuardrailFlags]],
    *,
    n_boot: int = 10000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Simulate all (Tier-1, Tier-2) Tier-R cascades, Pareto frontiers, and LOOCV stability."""
    t1_avail = [cid for cid in TIER1_IDS if f"tier_r_35:{cid}" in evals]
    t2_avail = [cid for cid in TIER2_IDS if f"tier_r_35:{cid}" in evals]
    if not t1_avail or not t2_avail:
        return {
            "config": {"n_boot": n_boot, "seed": seed, "loocv_budget": LOOCV_BUDGET},
            "skipped": True,
            "pairs": [],
            "pareto_frontier_cost": [],
            "pareto_frontier_latency": [],
            "oracle_frontier_cost": [],
        }

    ref_scores = evals[f"tier_r_35:{t1_avail[0]}"].quote_scores
    quote_ids = [qs.quote_id for qs in ref_scores]
    n_q = len(quote_ids)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_q, size=(n_boot, n_q))

    cost_profiles: dict[str, ModelCostProfile] = {}
    for cid in sorted(set(t1_avail + t2_avail)):
        key = f"tier_r_35:{cid}"
        cost_profiles[cid] = build_cost_profile(cid, quote_ids, pred_maps[key])

    pair_bundles: list[dict[str, Any]] = []
    all_deployable: list[dict[str, Any]] = []
    all_oracle: list[dict[str, Any]] = []
    seen_standalone: set[str] = set()
    seen_t1_base: set[str] = set()

    for t1_id in t1_avail:
        k1 = f"tier_r_35:{t1_id}"
        t1_ev = evals[k1]
        t1_flags = [tier_r_flags[k1][qid] for qid in quote_ids]
        for t2_id in t2_avail:
            k2 = f"tier_r_35:{t2_id}"
            bundle, deployable = _simulate_single_pair(
                t1_id,
                t2_id,
                t1_ev,
                evals[k2],
                t1_flags,
                cost_profiles[t1_id],
                cost_profiles[t2_id],
                boot_idx,
            )
            pair_bundles.append(bundle)
            for pt in deployable:
                if pt["policy"] == "standalone_tier2":
                    if t2_id in seen_standalone:
                        continue
                    seen_standalone.add(t2_id)
                elif pt["policy"] == "baseline_tier1_only":
                    if t1_id in seen_t1_base:
                        continue
                    seen_t1_base.add(t1_id)
                all_deployable.append(pt)
            all_oracle.extend(p for p in bundle["policies"] if p["policy"] == "oracle_upper_bound")

    return {
        "config": {
            "n_boot": n_boot,
            "seed": seed,
            "tier1_pool": t1_avail,
            "tier2_pool": t2_avail,
            "confidence_taus": list(CONFIDENCE_TAUS),
            "hybrid_taus": list(HYBRID_TAUS),
            "loocv_conf_grid": list(LOOCV_CONF_GRID),
            "loocv_budget": LOOCV_BUDGET,
            "non_inferiority_margin": NON_INFERIORITY_MARGIN,
        },
        "skipped": False,
        "cost_profiles": {
            cid: {
                "cost_source": prof.cost_source,
                "mean_usd": prof.mean_usd,
                "total_usd": prof.total_usd,
            }
            for cid, prof in sorted(cost_profiles.items())
        },
        "pairs": pair_bundles,
        "pareto_frontier_cost": extract_pareto_frontier(all_deployable, x_key="blended_cost_per_quote"),
        "pareto_frontier_latency": extract_pareto_frontier(all_deployable, x_key="blended_mean_latency_s"),
        "oracle_frontier_cost": extract_pareto_frontier(all_oracle, x_key="blended_cost_per_quote"),
    }
