"""Pure-Python + NumPy statistical tests, calibration metrics, and TARa@3 determinism."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from benchmarks.analysis.metrics import QuoteScore

_Z_95 = 1.959963984540054


def _safe_ratio(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def wilson_ci(successes: int, total: int, z: float = _Z_95) -> dict[str, float]:
    """Compute binomial proportion and two-sided Wilson score interval."""
    if total <= 0:
        return {"rate": 0.0, "low": 0.0, "high": 0.0, "k": successes, "n": total}
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    return {
        "rate": round(p_hat, 4),
        "low": round(max(0.0, center - half_width), 4),
        "high": round(min(1.0, center + half_width), 4),
        "k": successes,
        "n": total,
    }


def _binom_pmf(k: int, n: int) -> float:
    if n <= 900:
        return math.comb(n, k) * (0.5**n)
    log_p = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)
    return math.exp(log_p)


def exact_mcnemar(b: int, c: int) -> dict[str, Any]:
    """Exact two-sided McNemar test via binomial sum over discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "p_value": 1.0}
    k = min(b, c)
    tail = sum(_binom_pmf(i, n) for i in range(k + 1))
    p_val = min(1.0, 2.0 * tail)
    return {"b": int(b), "c": int(c), "n_discordant": int(n), "p_value": round(p_val, 6)}


def _mpn_arrays(scores: list[QuoteScore]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.array([s.field_tp["Manufacturer Part Number"] for s in scores], dtype=np.float64)
    pred = np.array([s.field_pred["Manufacturer Part Number"] for s in scores], dtype=np.float64)
    gt = np.array([s.field_gt["Manufacturer Part Number"] for s in scores], dtype=np.float64)
    return tp, pred, gt


def _micro_f1_vec(tp_sum: np.ndarray, pred_sum: np.ndarray, gt_sum: np.ndarray) -> np.ndarray:
    denom = pred_sum + gt_sum
    out = np.zeros_like(denom, dtype=np.float64)
    np.divide(2.0 * tp_sum, denom, out=out, where=denom > 0)
    return out


def bootstrap_mpn_f1_ci(
    scores: list[QuoteScore],
    n_boot: int = 10000,
    seed: int = 2027,
) -> dict[str, float]:
    """Paired-quote nonparametric bootstrap 95% CI for micro-averaged MPN F1."""
    if not scores:
        return {"point": 0.0, "low": 0.0, "high": 0.0, "n_quotes": 0}
    tp, pred, gt = _mpn_arrays(scores)
    point = float(_micro_f1_vec(np.array([tp.sum()]), np.array([pred.sum()]), np.array([gt.sum()]))[0])
    n = len(scores)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_f1 = _micro_f1_vec(tp[idx].sum(axis=1), pred[idx].sum(axis=1), gt[idx].sum(axis=1))
    low, high = np.percentile(boot_f1, [2.5, 97.5])
    return {
        "point": round(point, 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
        "n_quotes": n,
    }


def paired_bootstrap_mpn_f1(
    scores_a: list[QuoteScore],
    scores_b: list[QuoteScore],
    n_boot: int = 10000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Paired quote bootstrap 95% CI and two-sided p-value for micro MPN F1 (A - B)."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("Paired bootstrap requires equal, non-empty score lists.")
    tp_a, pr_a, gt_a = _mpn_arrays(scores_a)
    tp_b, pr_b, gt_b = _mpn_arrays(scores_b)
    f1_a = float(_micro_f1_vec(np.array([tp_a.sum()]), np.array([pr_a.sum()]), np.array([gt_a.sum()]))[0])
    f1_b = float(_micro_f1_vec(np.array([tp_b.sum()]), np.array([pr_b.sum()]), np.array([gt_b.sum()]))[0])

    n = len(scores_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_a = _micro_f1_vec(tp_a[idx].sum(axis=1), pr_a[idx].sum(axis=1), gt_a[idx].sum(axis=1))
    boot_b = _micro_f1_vec(tp_b[idx].sum(axis=1), pr_b[idx].sum(axis=1), gt_b[idx].sum(axis=1))
    deltas = boot_a - boot_b
    low, high = np.percentile(deltas, [2.5, 97.5])
    p_le = (int(np.sum(deltas <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(deltas >= 0.0)) + 1) / (n_boot + 1)
    p_val = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "f1_a": round(f1_a, 4),
        "f1_b": round(f1_b, 4),
        "delta": round(f1_a - f1_b, 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "p_value": round(float(p_val), 6),
        "n_quotes": n,
        "n_boot": n_boot,
    }


def paired_permutation_test(
    vals_a: list[float],
    vals_b: list[float],
    n_perm: int = 10000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Two-sided sign-flip paired permutation test on quote-level MPN F1 differences."""
    if len(vals_a) != len(vals_b) or not vals_a:
        raise ValueError("Paired permutation test requires equal, non-empty value lists.")
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    obs = float(np.mean(diffs))
    if np.all(diffs == 0.0):
        return {"mean_diff": 0.0, "p_value": 1.0, "n_quotes": len(vals_a), "n_perm": n_perm}

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(diffs)))
    perm_means = (signs @ diffs) / len(diffs)
    exceed = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
    p_val = (exceed + 1) / (n_perm + 1)
    return {
        "mean_diff": round(obs, 4),
        "p_value": round(float(p_val), 6),
        "n_quotes": len(vals_a),
        "n_perm": n_perm,
    }


def compute_ece(conf_pairs: list[tuple[float, bool]], n_bins: int = 10) -> dict[str, Any]:
    """Compute equal-width Expected Calibration Error over (confidence, is_correct) pairs."""
    if not conf_pairs:
        return {"ece": None, "n_items": 0, "accuracy": None, "mean_confidence": None, "bins": []}

    clipped = [(min(1.0, max(0.0, float(c))), 1.0 if ok else 0.0) for c, ok in conf_pairs]
    confs = np.array([c for c, _ in clipped], dtype=np.float64)
    accs = np.array([a for _, a in clipped], dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(clipped)
    ece = 0.0
    bins: list[dict[str, Any]] = []

    for idx in range(n_bins):
        lo, hi = float(bin_edges[idx]), float(bin_edges[idx + 1])
        mask = (confs >= lo) & (confs <= hi if idx == n_bins - 1 else confs < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        b_conf = float(np.mean(confs[mask]))
        b_acc = float(np.mean(accs[mask]))
        ece += (count / total) * abs(b_acc - b_conf)
        bins.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": count,
                "mean_confidence": round(b_conf, 4),
                "accuracy": round(b_acc, 4),
            }
        )

    return {
        "ece": round(float(ece), 4),
        "n_items": total,
        "accuracy": round(float(np.mean(accs)), 4),
        "mean_confidence": round(float(np.mean(confs)), 4),
        "bins": bins,
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    idx = 0
    while idx < len(sorted_vals):
        end = idx + 1
        while end < len(sorted_vals) and sorted_vals[end] == sorted_vals[idx]:
            end += 1
        avg_rank = 0.5 * (idx + 1 + end)
        ranks[order[idx:end]] = avg_rank
        idx = end
    return ranks


def compute_error_detection_auroc(conf_pairs: list[tuple[float, bool]]) -> float | None:
    """Compute Mann-Whitney AUROC for detecting item errors using score = 1 - confidence."""
    if not conf_pairs:
        return None
    err_flags = np.array([not ok for _, ok in conf_pairs], dtype=bool)
    n_pos = int(np.sum(err_flags))
    n_neg = len(err_flags) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    risk_scores = np.array([1.0 - min(1.0, max(0.0, float(c))) for c, _ in conf_pairs])
    ranks = _average_ranks(risk_scores)
    rank_sum_pos = float(np.sum(ranks[err_flags]))
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / (n_pos * n_neg), 4)


def _micro_mpn_f1_from_scores(scores: list[QuoteScore]) -> float:
    tp = sum(s.field_tp["Manufacturer Part Number"] for s in scores)
    pred = sum(s.field_pred["Manufacturer Part Number"] for s in scores)
    gt = sum(s.field_gt["Manufacturer Part Number"] for s in scores)
    return _safe_ratio(2.0 * tp, pred + gt)


def compute_tara3(passes: list[list[QuoteScore]]) -> dict[str, Any]:
    """Compute 3-pass TARa@3 exact-output determinism and MPN F1 spread metrics."""
    if len(passes) < 2:
        raise ValueError("TARa@3 requires at least 2 repeated passes.")
    by_id_passes = [{s.quote_id: s for s in p} for p in passes]
    quote_ids = [s.quote_id for s in passes[0]]
    identical_count = sum(
        1 for qid in quote_ids if len({p[qid].normalized_hybrid_json for p in by_id_passes}) == 1
    )
    pass_f1s = [_micro_mpn_f1_from_scores(p) for p in passes]
    scanned_f1s = [
        _micro_mpn_f1_from_scores([s for s in p if s.archetype == "scanned_pdf"]) for p in passes
    ]
    n_passes = len(passes)
    f1_arr = np.asarray(pass_f1s, dtype=np.float64)
    sc_arr = np.asarray(scanned_f1s, dtype=np.float64)
    ddof = 1 if n_passes > 1 else 0

    return {
        "n_passes": n_passes,
        "total_quotes": len(quote_ids),
        "all_identical_quotes": identical_count,
        "tara3_rate": round(_safe_ratio(identical_count, len(quote_ids)), 4),
        "per_pass_mpn_f1": [round(v, 4) for v in pass_f1s],
        "mpn_f1_mean": round(float(np.mean(f1_arr)), 4),
        "mpn_f1_std": round(float(np.std(f1_arr, ddof=ddof)), 4),
        "mpn_f1_spread": round(float(np.max(f1_arr) - np.min(f1_arr)), 4),
        "per_pass_scanned_mpn_f1": [round(v, 4) for v in scanned_f1s],
        "scanned_mpn_f1_mean": round(float(np.mean(sc_arr)), 4),
        "scanned_mpn_f1_std": round(float(np.std(sc_arr, ddof=ddof)), 4),
        "scanned_mpn_f1_spread": round(float(np.max(sc_arr) - np.min(sc_arr)), 4),
        "non_identical_archetypes": dict(
            sorted(
                Counter(
                    by_id_passes[0][qid].archetype
                    for qid in quote_ids
                    if len({p[qid].normalized_hybrid_json for p in by_id_passes}) > 1
                ).items()
            )
        ),
    }


def mcnemar_pair_counts(
    scores_a: list[QuoteScore],
    scores_b: list[QuoteScore],
) -> tuple[int, int]:
    """Return discordant quote-level MPN Exact Match counts (b=A only, c=B only)."""
    b = 0
    c = 0
    for sa, sb in zip(scores_a, scores_b, strict=True):
        if sa.mpn_em and not sb.mpn_em:
            b += 1
        elif sb.mpn_em and not sa.mpn_em:
            c += 1
    return b, c
