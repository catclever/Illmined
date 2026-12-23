"""Unified evaluation report rendering (Markdown + JSON) and ICL Gate verdict.

Zero top-level MLX imports so reports can be generated, diffed, and tested in
CPU-only or sandboxed environments.
"""

from __future__ import annotations

import json
import os
from typing import Any

ICL_GATE_MIN_RECALL = 0.85
ICL_GATE_MAX_DROP = 0.05


def evaluate_icl_gate(
    results: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    min_recall: float = ICL_GATE_MIN_RECALL,
    max_drop: float = ICL_GATE_MAX_DROP,
) -> dict[str, Any]:
    """Evaluate the Fictional ICL Blind Test pass/fail gate.

    When unseen ``holdout_fact_recall`` is present (i.e. not ``None``), the gate
    additionally requires ``holdout_fact_recall >= min_recall`` and
    ``holdout_loop_count == 0`` to PASS.
    """
    icl = results.get("fictional_icl")
    if not isinstance(icl, dict):
        return {
            "status": "SKIPPED",
            "reason": "fictional_icl suite was not executed",
            "recall": None,
            "dev_recall": None,
            "holdout_recall": None,
            "baseline_recall": None,
            "delta_recall": None,
            "loop_count": 0,
            "holdout_loop_count": 0,
            "min_recall_threshold": min_recall,
            "max_drop_threshold": max_drop,
        }

    recall = float(icl.get("overall_fact_recall", 0.0))
    loop_count = int(icl.get("loop_count", 0))
    raw_dev_recall = icl.get("dev_fact_recall")
    dev_recall = float(raw_dev_recall) if raw_dev_recall is not None else None
    raw_holdout_recall = icl.get("holdout_fact_recall")
    holdout_recall = float(raw_holdout_recall) if raw_holdout_recall is not None else None
    holdout_loop_count = int(icl.get("holdout_loop_count", 0))

    base_icl = baseline.get("fictional_icl") if isinstance(baseline, dict) else None
    baseline_recall = (
        float(base_icl["overall_fact_recall"])
        if isinstance(base_icl, dict) and "overall_fact_recall" in base_icl
        else None
    )
    delta_recall = (recall - baseline_recall) if baseline_recall is not None else None

    failures: list[str] = []
    if loop_count > 0:
        failures.append(f"detected {loop_count} degenerate repetition loop(s) in ICL answers")
    if recall < min_recall:
        failures.append(f"fact recall {recall * 100:.1f}% < minimum {min_recall * 100:.1f}%")
    if delta_recall is not None and delta_recall < -max_drop - 1e-9:
        failures.append(
            f"recall drop {delta_recall * 100:+.1f} pp exceeds max allowed {-max_drop * 100:.1f} pp"
        )

    if holdout_recall is not None:
        if holdout_loop_count > 0:
            failures.append(
                f"detected {holdout_loop_count} degenerate repetition loop(s) in holdout ICL answers"
            )
        if holdout_recall < min_recall:
            failures.append(
                f"holdout fact recall {holdout_recall * 100:.1f}% < minimum {min_recall * 100:.1f}%"
            )

    if failures:
        status = "FAIL"
        reason = "; ".join(failures)
    else:
        status = "PASS"
        holdout_suffix = (
            f", holdout {holdout_recall * 100:.1f}% (0 holdout loops)"
            if holdout_recall is not None
            else ""
        )
        if delta_recall is not None:
            reason = (
                f"fact recall {recall * 100:.1f}% (Δ {delta_recall * 100:+.1f} pp vs baseline)"
                f"{holdout_suffix} with 0 degenerate loops"
            )
        else:
            reason = (
                f"fact recall {recall * 100:.1f}% >= {min_recall * 100:.1f}%"
                f"{holdout_suffix} with 0 degenerate loops"
            )

    return {
        "status": status,
        "reason": reason,
        "recall": recall,
        "dev_recall": dev_recall,
        "holdout_recall": holdout_recall,
        "baseline_recall": baseline_recall,
        "delta_recall": delta_recall,
        "loop_count": loop_count,
        "holdout_loop_count": holdout_loop_count,
        "min_recall_threshold": min_recall,
        "max_drop_threshold": max_drop,
    }


def _get_nested(data: dict[str, Any] | None, *keys: str) -> Any:
    cur: Any = data
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _fmt_params(val: Any) -> str:
    if val is None:
        return "-"
    v = float(val)
    if v >= 1e9:
        return f"{v / 1e9:.3f}B"
    if v >= 1e6:
        return f"{v / 1e6:.2f}M"
    return f"{int(v):,}"


def _fmt_float(val: Any, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}{suffix}"


def _fmt_pct_ratio(val: Any, digits: int = 1) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100.0:.{digits}f}%"


def _fmt_rel_delta(cur: Any, base: Any, digits: int = 1) -> str:
    if cur is None or base is None:
        return "-"
    base_f = float(base)
    if base_f == 0.0:
        return "-"
    pct = (float(cur) - base_f) / base_f * 100.0
    return f"{pct:+.{digits}f}%"


def _fmt_pp_delta(cur: Any, base: Any, scale: float = 1.0, digits: int = 1) -> str:
    if cur is None or base is None:
        return "-"
    diff = (float(cur) - float(base)) * scale
    return f"{diff:+.{digits}f} pp"


def _fmt_ppl_delta(cur: Any, base: Any) -> str:
    if cur is None or base is None:
        return "-"
    cur_f, base_f = float(cur), float(base)
    diff = cur_f - base_f
    if base_f == 0.0:
        return f"{diff:+.2f}"
    pct = diff / base_f * 100.0
    return f"{diff:+.2f} ({pct:+.1f}%)"


def _extract_footprint_metric(data: dict[str, Any] | None, key: str) -> Any:
    val = _get_nested(data, "speed_memory", key)
    if val is not None:
        return val
    return _get_nested(data, "footprint", key)


def render_markdown_report(
    results: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> str:
    """Render a clean 5-dimensional Markdown evaluation report."""
    model_label = results.get("model_label", "unknown-model")
    timestamp = results.get("timestamp_utc", "")
    fast_mode = bool(results.get("fast_mode", False))
    suites = results.get("suites_requested", [])

    gate = evaluate_icl_gate(results, baseline=baseline)
    gate_badge = f"**{gate['status']}** — {gate['reason']}"

    lines: list[str] = [
        f"# Illmined Evaluation Report: `{model_label}`",
        "",
        f"- **Timestamp (UTC)**: `{timestamp or 'n/a'}`",
        f"- **Mode**: `{'fast' if fast_mode else 'full'}`",
        f"- **Suites**: `{', '.join(suites) if suites else 'n/a'}`",
    ]
    if baseline is not None:
        lines.append(f"- **Baseline**: `{baseline.get('model_label', 'baseline')}`")
    lines.append(f"- **Fictional ICL Blind Test Gate**: {gate_badge}")
    lines.append("")

    # Quick delta headline when comparing against baseline
    if baseline is not None:
        d_params = _fmt_rel_delta(
            _extract_footprint_metric(results, "logical_params"),
            _extract_footprint_metric(baseline, "logical_params"),
        )
        d_weight = _fmt_rel_delta(
            _extract_footprint_metric(results, "weight_gb"),
            _extract_footprint_metric(baseline, "weight_gb"),
        )
        d_kv = _fmt_rel_delta(
            _get_nested(results, "speed_memory", "kv_cache_mb_at_2k"),
            _get_nested(baseline, "speed_memory", "kv_cache_mb_at_2k"),
        )
        d_icl = _fmt_pp_delta(
            _get_nested(results, "fictional_icl", "overall_fact_recall"),
            _get_nested(baseline, "fictional_icl", "overall_fact_recall"),
            scale=100.0,
        )
        d_ppl = _fmt_ppl_delta(
            _get_nested(results, "wikitext_ppl", "ppl"),
            _get_nested(baseline, "wikitext_ppl", "ppl"),
        )
        d_hs = _fmt_pp_delta(
            _get_nested(results, "hellaswag", "accuracy_pct"),
            _get_nested(baseline, "hellaswag", "accuracy_pct"),
            scale=1.0,
        )
        d_prefill = _fmt_rel_delta(
            _get_nested(results, "speed_memory", "prefill_tok_s"),
            _get_nested(baseline, "speed_memory", "prefill_tok_s"),
        )
        d_decode = _fmt_rel_delta(
            _get_nested(results, "speed_memory", "decode_tok_s"),
            _get_nested(baseline, "speed_memory", "decode_tok_s"),
        )
        lines.extend(
            [
                "## Baseline Comparison Delta Summary",
                "",
                "| ΔParams% | ΔWeight% | ΔKV% | ΔICL | ΔPPL | ΔHellaSwag | ΔPrefill% | ΔDecode% | ICL Gate |",
                "|---|---|---|---|---|---|---|---|---|",
                (
                    f"| {d_params} | {d_weight} | {d_kv} | {d_icl} | {d_ppl} "
                    f"| {d_hs} | {d_prefill} | {d_decode} | **{gate['status']}** |"
                ),
                "",
            ]
        )

    # 5-Dimension Summary Table
    rows: list[tuple[str, str, str, str, str]] = [
        (
            "1. Footprint & Memory",
            "Logical Params",
            _fmt_params(_extract_footprint_metric(results, "logical_params")),
            _fmt_params(_extract_footprint_metric(baseline, "logical_params")),
            _fmt_rel_delta(
                _extract_footprint_metric(results, "logical_params"),
                _extract_footprint_metric(baseline, "logical_params"),
            ),
        ),
        (
            "1. Footprint & Memory",
            "Weight Size (GB)",
            _fmt_float(_extract_footprint_metric(results, "weight_gb"), 3),
            _fmt_float(_extract_footprint_metric(baseline, "weight_gb"), 3),
            _fmt_rel_delta(
                _extract_footprint_metric(results, "weight_gb"),
                _extract_footprint_metric(baseline, "weight_gb"),
            ),
        ),
        (
            "1. Footprint & Memory",
            "Active Memory (GB)",
            _fmt_float(_get_nested(results, "speed_memory", "active_mem_gb"), 3),
            _fmt_float(_get_nested(baseline, "speed_memory", "active_mem_gb"), 3),
            _fmt_rel_delta(
                _get_nested(results, "speed_memory", "active_mem_gb"),
                _get_nested(baseline, "speed_memory", "active_mem_gb"),
            ),
        ),
        (
            "1. Footprint & Memory",
            "Peak Memory (GB)",
            _fmt_float(_get_nested(results, "speed_memory", "peak_mem_gb"), 3),
            _fmt_float(_get_nested(baseline, "speed_memory", "peak_mem_gb"), 3),
            _fmt_rel_delta(
                _get_nested(results, "speed_memory", "peak_mem_gb"),
                _get_nested(baseline, "speed_memory", "peak_mem_gb"),
            ),
        ),
        (
            "1. Footprint & Memory",
            "KV Cache @2K (MB)",
            _fmt_float(_get_nested(results, "speed_memory", "kv_cache_mb_at_2k"), 2),
            _fmt_float(_get_nested(baseline, "speed_memory", "kv_cache_mb_at_2k"), 2),
            _fmt_rel_delta(
                _get_nested(results, "speed_memory", "kv_cache_mb_at_2k"),
                _get_nested(baseline, "speed_memory", "kv_cache_mb_at_2k"),
            ),
        ),
        (
            "2. Fictional ICL Gate",
            "Fact Recall",
            _fmt_pct_ratio(_get_nested(results, "fictional_icl", "overall_fact_recall")),
            _fmt_pct_ratio(_get_nested(baseline, "fictional_icl", "overall_fact_recall")),
            _fmt_pp_delta(
                _get_nested(results, "fictional_icl", "overall_fact_recall"),
                _get_nested(baseline, "fictional_icl", "overall_fact_recall"),
                scale=100.0,
            ),
        ),
        (
            "2. Fictional ICL Gate",
            "ICL Dev Recall",
            _fmt_pct_ratio(_get_nested(results, "fictional_icl", "dev_fact_recall")),
            _fmt_pct_ratio(_get_nested(baseline, "fictional_icl", "dev_fact_recall")),
            _fmt_pp_delta(
                _get_nested(results, "fictional_icl", "dev_fact_recall"),
                _get_nested(baseline, "fictional_icl", "dev_fact_recall"),
                scale=100.0,
            ),
        ),
        (
            "2. Fictional ICL Gate",
            "ICL Holdout Recall",
            _fmt_pct_ratio(_get_nested(results, "fictional_icl", "holdout_fact_recall")),
            _fmt_pct_ratio(_get_nested(baseline, "fictional_icl", "holdout_fact_recall")),
            _fmt_pp_delta(
                _get_nested(results, "fictional_icl", "holdout_fact_recall"),
                _get_nested(baseline, "fictional_icl", "holdout_fact_recall"),
                scale=100.0,
            ),
        ),
        (
            "2. Fictional ICL Gate",
            "Question Exact Pass",
            _fmt_pct_ratio(_get_nested(results, "fictional_icl", "question_pass_rate")),
            _fmt_pct_ratio(_get_nested(baseline, "fictional_icl", "question_pass_rate")),
            _fmt_pp_delta(
                _get_nested(results, "fictional_icl", "question_pass_rate"),
                _get_nested(baseline, "fictional_icl", "question_pass_rate"),
                scale=100.0,
            ),
        ),
        (
            "2. Fictional ICL Gate",
            "ICL Degenerate Loops",
            str(_get_nested(results, "fictional_icl", "loop_count"))
            if _get_nested(results, "fictional_icl", "loop_count") is not None
            else "-",
            str(_get_nested(baseline, "fictional_icl", "loop_count"))
            if _get_nested(baseline, "fictional_icl", "loop_count") is not None
            else "-",
            "-",
        ),
        (
            "3. Language Modeling",
            "WikiText-2 PPL (↓)",
            _fmt_float(_get_nested(results, "wikitext_ppl", "ppl"), 3),
            _fmt_float(_get_nested(baseline, "wikitext_ppl", "ppl"), 3),
            _fmt_ppl_delta(
                _get_nested(results, "wikitext_ppl", "ppl"),
                _get_nested(baseline, "wikitext_ppl", "ppl"),
            ),
        ),
        (
            "4. Commonsense",
            "HellaSwag Acc (↑)",
            _fmt_float(_get_nested(results, "hellaswag", "accuracy_pct"), 2, "%"),
            _fmt_float(_get_nested(baseline, "hellaswag", "accuracy_pct"), 2, "%"),
            _fmt_pp_delta(
                _get_nested(results, "hellaswag", "accuracy_pct"),
                _get_nested(baseline, "hellaswag", "accuracy_pct"),
                scale=1.0,
            ),
        ),
        (
            "5. Open Gen & Speed",
            "Open-Gen Distinct-2",
            _fmt_float(_get_nested(results, "open_gen", "mean_distinct_2"), 3),
            _fmt_float(_get_nested(baseline, "open_gen", "mean_distinct_2"), 3),
            _fmt_pp_delta(
                _get_nested(results, "open_gen", "mean_distinct_2"),
                _get_nested(baseline, "open_gen", "mean_distinct_2"),
                scale=100.0,
            ),
        ),
        (
            "5. Open Gen & Speed",
            "Open-Gen Distinct-3",
            _fmt_float(_get_nested(results, "open_gen", "mean_distinct_3"), 3),
            _fmt_float(_get_nested(baseline, "open_gen", "mean_distinct_3"), 3),
            _fmt_pp_delta(
                _get_nested(results, "open_gen", "mean_distinct_3"),
                _get_nested(baseline, "open_gen", "mean_distinct_3"),
                scale=100.0,
            ),
        ),
        (
            "5. Open Gen & Speed",
            "Open-Gen Loop Rate (↓)",
            _fmt_pct_ratio(_get_nested(results, "open_gen", "degenerate_loop_rate")),
            _fmt_pct_ratio(_get_nested(baseline, "open_gen", "degenerate_loop_rate")),
            _fmt_pp_delta(
                _get_nested(results, "open_gen", "degenerate_loop_rate"),
                _get_nested(baseline, "open_gen", "degenerate_loop_rate"),
                scale=100.0,
            ),
        ),
        (
            "5. Open Gen & Speed",
            "Prefill TTFT (s, ↓)",
            _fmt_float(_get_nested(results, "speed_memory", "prefill_ttft_s"), 3),
            _fmt_float(_get_nested(baseline, "speed_memory", "prefill_ttft_s"), 3),
            _fmt_rel_delta(
                _get_nested(results, "speed_memory", "prefill_ttft_s"),
                _get_nested(baseline, "speed_memory", "prefill_ttft_s"),
            ),
        ),
        (
            "5. Open Gen & Speed",
            "Prefill Speed (tok/s, ↑)",
            _fmt_float(_get_nested(results, "speed_memory", "prefill_tok_s"), 1),
            _fmt_float(_get_nested(baseline, "speed_memory", "prefill_tok_s"), 1),
            _fmt_rel_delta(
                _get_nested(results, "speed_memory", "prefill_tok_s"),
                _get_nested(baseline, "speed_memory", "prefill_tok_s"),
            ),
        ),
        (
            "5. Open Gen & Speed",
            "Decode Speed (tok/s, ↑)",
            _fmt_float(_get_nested(results, "speed_memory", "decode_tok_s"), 1),
            _fmt_float(_get_nested(baseline, "speed_memory", "decode_tok_s"), 1),
            _fmt_rel_delta(
                _get_nested(results, "speed_memory", "decode_tok_s"),
                _get_nested(baseline, "speed_memory", "decode_tok_s"),
            ),
        ),
    ]

    lines.append("## 5-Dimensional Unified Summary")
    lines.append("")
    if baseline is not None:
        lines.append("| Dimension | Metric | Current | Baseline | Delta |")
        lines.append("|---|---|---|---|---|")
        for dim, metric, cur_s, base_s, delta_s in rows:
            lines.append(f"| {dim} | {metric} | {cur_s} | {base_s} | {delta_s} |")
    else:
        lines.append("| Dimension | Metric | Value |")
        lines.append("|---|---|---|")
        for dim, metric, cur_s, _, _ in rows:
            lines.append(f"| {dim} | {metric} | {cur_s} |")
    lines.append("")

    # Architectural footprint breakdown
    fp = results.get("footprint") or results.get("speed_memory")
    if isinstance(fp, dict) and fp.get("num_layers"):
        kv_heads = fp.get("layer_kv_heads") or []
        inter_sizes = fp.get("layer_intermediate_sizes") or []
        quant_bits = fp.get("quantization_bits") or []
        lines.append("## Structural Architecture Footprint")
        lines.append("")
        lines.append(f"- **Layers**: `{fp.get('num_layers')}` (head_dim=`{fp.get('head_dim', 0)}`)")
        if kv_heads:
            lines.append(
                f"- **Per-layer KV Heads**: min=`{min(kv_heads)}`, max=`{max(kv_heads)}`, total=`{sum(kv_heads)}`"
            )
        if inter_sizes:
            avg_inter = sum(inter_sizes) / len(inter_sizes)
            lines.append(
                f"- **Per-layer MLP Intermediate Size**: min=`{min(inter_sizes)}`, max=`{max(inter_sizes)}`, avg=`{avg_inter:.1f}`"
            )
        lines.append(
            f"- **Quantized**: `{fp.get('is_quantized', False)}`"
            + (f" (bits={quant_bits})" if quant_bits else "")
        )
        lines.append("")

    # Per-case Fictional ICL breakdown
    icl = results.get("fictional_icl")
    if isinstance(icl, dict) and icl.get("cases"):
        lines.append("## Fictional ICL Blind Test Breakdown")
        lines.append("")
        dev_r = icl.get("dev_fact_recall")
        holdout_r = icl.get("holdout_fact_recall")
        if dev_r is not None or holdout_r is not None:
            dev_str = (
                f"{_fmt_pct_ratio(dev_r)} ({icl.get('dev_matched_facts', 0)}/{icl.get('dev_total_facts', 0)}, "
                f"loops={icl.get('dev_loop_count', 0)})"
                if dev_r is not None
                else "-"
            )
            holdout_str = (
                f"{_fmt_pct_ratio(holdout_r)} ({icl.get('holdout_matched_facts', 0)}/{icl.get('holdout_total_facts', 0)}, "
                f"loops={icl.get('holdout_loop_count', 0)})"
                if holdout_r is not None
                else "-"
            )
            lines.append(
                f"- **ICL Dev Recall**: {dev_str} | **ICL Holdout Recall**: {holdout_str}"
            )
            lines.append("")
        lines.append("| Case ID | Split | Lang | Matched Facts | Fact Recall | Questions Passed | Loop Detected |")
        lines.append("|---|---|---|---|---|---|---|")
        for case in icl["cases"]:
            lines.append(
                f"| `{case['case_id']}` | {case.get('split', '-')} | {case.get('language', '-')} "
                f"| {case['matched_facts']}/{case['total_facts']} "
                f"| {case['fact_recall'] * 100:.1f}% "
                f"| {case['passed_questions']}/{case['num_questions']} "
                f"| {'YES' if case.get('has_loop') else 'NO'} |"
            )
        lines.append("")

    # Open-generation diagnostics
    og = results.get("open_gen")
    if isinstance(og, dict) and og.get("samples"):
        lines.append("## Open-Generation Diagnostics")
        lines.append("")
        lines.append("| QID | Category | Tokens | Distinct-2 | Distinct-3 | Loop | Preview |")
        lines.append("|---|---|---|---|---|---|---|")
        for sample in og["samples"]:
            rep = sample.get("repetition_metrics", {})
            preview = (sample.get("generated_text") or "").replace("\n", " ").replace("|", "\\|").strip()
            if len(preview) > 80:
                preview = preview[:77] + "..."
            lines.append(
                f"| {sample.get('question_id', '-')} | {sample.get('category', '-')} "
                f"| {sample.get('generated_tokens', 0)} "
                f"| {rep.get('distinct_2', 0.0):.3f} | {rep.get('distinct_3', 0.0):.3f} "
                f"| {'YES' if rep.get('is_degenerate_loop') else 'NO'} | {preview} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_eval_report(
    results: dict[str, Any],
    output_dir: str,
    run_name: str,
    baseline_path: str | None = None,
) -> tuple[str, str]:
    """Persist structured JSON and rendered Markdown reports to ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)

    baseline: dict[str, Any] | None = None
    if baseline_path:
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline = json.load(f)

    # Refresh ICL gate in saved payload if baseline was supplied
    payload = dict(results)
    payload["icl_gate"] = evaluate_icl_gate(payload, baseline=baseline)

    json_path = os.path.join(output_dir, f"{run_name}.json")
    md_path = os.path.join(output_dir, f"{run_name}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    markdown = render_markdown_report(payload, baseline=baseline)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    return json_path, md_path
