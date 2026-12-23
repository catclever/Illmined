"""Unified 5-dimensional evaluation suite for Illmined structural pruning.

Pure data, metric, and reporting utilities are safe to import without an active
Apple Silicon Metal device; MLX/mlx-lm runtime modules are loaded lazily inside
benchmark execution functions.
"""

from .fictional_icl import (
    DEV_ICL_CASE_IDS,
    FICTIONAL_ICL_CASES,
    HOLDOUT_ICL_CASE_IDS,
    apply_chat_template_safe,
    format_fictional_prompt,
    score_fictional_answer,
    strip_thinking_block,
)
from .metrics import (
    compute_ppl_from_nll,
    compute_repetition_metrics,
    compute_sliding_window_spans,
    estimate_kv_cache_bytes,
    inspect_model_footprint,
)
from .paired_speed import render_paired_speed_markdown, summarize_paired_trials_np
from .pareto_table import render_pareto_markdown
from .report import (
    ICL_GATE_MAX_DROP,
    ICL_GATE_MIN_RECALL,
    evaluate_icl_gate,
    render_markdown_report,
    save_eval_report,
)

__all__ = [
    "DEV_ICL_CASE_IDS",
    "FICTIONAL_ICL_CASES",
    "HOLDOUT_ICL_CASE_IDS",
    "ICL_GATE_MAX_DROP",
    "ICL_GATE_MIN_RECALL",
    "apply_chat_template_safe",
    "compute_ppl_from_nll",
    "compute_repetition_metrics",
    "compute_sliding_window_spans",
    "estimate_kv_cache_bytes",
    "evaluate_icl_gate",
    "format_fictional_prompt",
    "inspect_model_footprint",
    "render_markdown_report",
    "render_paired_speed_markdown",
    "render_pareto_markdown",
    "save_eval_report",
    "score_fictional_answer",
    "strip_thinking_block",
    "summarize_paired_trials_np",
]
