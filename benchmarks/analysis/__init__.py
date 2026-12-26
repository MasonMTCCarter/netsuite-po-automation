"""Verification, statistical audit, and figure pipeline for KU Spring 2027 benchmarks."""

from benchmarks.analysis.loader import (
    LoadResult,
    audit_train_test_leakage,
    load_deduplicated_predictions,
    load_jsonl,
)
from benchmarks.analysis.metrics import (
    ContenderEvaluation,
    QuoteScore,
    compute_max_tokens_deltas,
    evaluate_contender,
)
from benchmarks.analysis.registry import (
    CONTENDER_REGISTRY,
    HEADLINE_PAIRS,
    VARIANCE_SPECS,
    ContenderSpec,
    HeadlinePair,
    VarianceSpec,
)
from benchmarks.analysis.stats import (
    bootstrap_mpn_f1_ci,
    compute_ece,
    compute_error_detection_auroc,
    compute_tara3,
    exact_mcnemar,
    paired_bootstrap_mpn_f1,
    paired_permutation_test,
    wilson_ci,
)

__all__ = [
    "CONTENDER_REGISTRY",
    "ContenderEvaluation",
    "ContenderSpec",
    "HEADLINE_PAIRS",
    "HeadlinePair",
    "LoadResult",
    "QuoteScore",
    "VARIANCE_SPECS",
    "VarianceSpec",
    "audit_train_test_leakage",
    "bootstrap_mpn_f1_ci",
    "compute_ece",
    "compute_error_detection_auroc",
    "compute_max_tokens_deltas",
    "compute_tara3",
    "evaluate_contender",
    "exact_mcnemar",
    "load_deduplicated_predictions",
    "load_jsonl",
    "paired_bootstrap_mpn_f1",
    "paired_permutation_test",
    "wilson_ci",
]
