"""Pure-Python Pareto Frontier & Ablation Table renderer (library + CLI).

Aggregates multiple Illmined evaluation report JSONs alongside optional
same-process paired speed benchmark JSONs into a unified Memory-Quality-Speed
Pareto Frontier Markdown table.

Strictly zero top-level ``mlx`` imports so reports can be compiled in any
CPU-only or sandboxed environment.

Example CLI usage:
    .venv/bin/python -m structural_pruning.eval.pareto_table \
        --reports structural_pruning/outputs/eval/qwen3_1.7b_q4.json \
                  structural_pruning/outputs/eval/qwen3_1.7b_3d_q4.json \
        --paired-speeds structural_pruning/outputs/eval/paired_3d_vs_q4.json \
        --output structural_pruning/outputs/eval/pareto_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .report import _extract_footprint_metric, _fmt_float, _fmt_params, _fmt_pct_ratio, _get_nested

_CompositeKey = tuple[str, int | None, int | None]


def _normalize_model_path(raw_path: Any) -> str | None:
    if isinstance(raw_path, str):
        cleaned = raw_path.strip().rstrip("/")
        if cleaned:
            return cleaned
    return None


def _extract_quant_spec(meta: Any) -> tuple[int | None, int | None]:
    if not isinstance(meta, dict):
        return (None, None)
    bits = meta.get("quantize_bits")
    gs = meta.get("group_size")
    if bits is None:
        pruned_cfg = meta.get("pruned_config")
        if isinstance(pruned_cfg, dict) and isinstance(pruned_cfg.get("quantization"), dict):
            bits = pruned_cfg["quantization"].get("bits")
            gs = pruned_cfg["quantization"].get("group_size")
    bits_int = int(bits) if bits is not None else None
    gs_int = int(gs) if (bits_int is not None and gs is not None) else None
    return (bits_int, gs_int)


def _format_composite_key(key: _CompositeKey) -> str:
    path_str, bits, gs = key
    return f"__composite__::{path_str}::{bits}::{gs}"


def _report_identity(report: dict[str, Any]) -> tuple[str | None, _CompositeKey | None, bool, tuple[int | None, int | None]]:
    meta = report.get("metadata")
    label_raw = report.get("model_label")
    label = label_raw.strip() if isinstance(label_raw, str) and label_raw.strip() else None
    norm_path = _normalize_model_path(_get_nested(report, "metadata", "model_path"))
    quant_spec = _extract_quant_spec(meta)
    is_pruned = bool(isinstance(meta, dict) and meta.get("is_pruned_checkpoint") is True)
    comp_key = (norm_path, quant_spec[0], quant_spec[1]) if norm_path is not None else None
    return label, comp_key, is_pruned, quant_spec


def _entry_identity(entry: dict[str, Any]) -> tuple[str | None, _CompositeKey | None, bool, tuple[int | None, int | None]]:
    meta = entry.get("candidate_metadata")
    label_raw = entry.get("candidate_label")
    label = label_raw.strip() if isinstance(label_raw, str) and label_raw.strip() else None
    norm_path = _normalize_model_path(
        _get_nested(entry, "candidate_metadata", "model_path") or entry.get("candidate_path")
    )
    quant_spec = _extract_quant_spec(meta)
    is_pruned = bool(isinstance(meta, dict) and meta.get("is_pruned_checkpoint") is True)
    comp_key = (norm_path, quant_spec[0], quant_spec[1]) if norm_path is not None else None
    return label, comp_key, is_pruned, quant_spec


def _quant_compatible(
    report_quant: tuple[int | None, int | None],
    entry: dict[str, Any],
) -> bool:
    """Return True unless ``entry`` explicitly specifies a different ``(bits, group_size)``."""
    meta = entry.get("candidate_metadata")
    if not isinstance(meta, dict):
        return True
    if "quantize_bits" not in meta and not isinstance(
        _get_nested(meta, "pruned_config", "quantization"), dict
    ):
        return True
    return _extract_quant_spec(meta) == report_quant


# Bug fix (Task data_driven_sensitivity_schedule_011):
# 1. Problem fixed: Previously `_load_paired_speed_map` and `_find_paired_speed`
#    keyed entries by bare `candidate_path` and its basename (e.g. `"Qwen/Qwen3-1.7B"`
#    and `"Qwen3-1.7B"`). When multiple pure-quantization configs shared the same
#    `model_path` (BF16, Q4 g64, Q3 g32, Q3 g64), the last loaded paired-speed JSON
#    overwrote `"Qwen/Qwen3-1.7B"` and caused BF16 and Q4-g64 baseline rows to inherit
#    Q3-g64's paired speedup (`+1.7%`) instead of `-`.
# 2. Method: Index paired-speed entries by exact `candidate_label` and composite key
#    `(normalized_model_path, quantize_bits, group_size)`. Match reports strictly via
#    exact `model_label == candidate_label` OR exact `(model_path, quantize_bits,
#    group_size)` match, allowing bare `model_path`/basename fallback ONLY when
#    `is_pruned_checkpoint is True` (unique checkpoint directory) and quantization
#    specs do not conflict.
# 3. Caveat: Never index bare `candidate_path` for unpruned HF model IDs; always
#    disambiguate by `(bits, group_size)` or exact `candidate_label`.
def _find_paired_speed(
    report: dict[str, Any],
    paired_speeds: dict[Any, dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if not paired_speeds:
        return None

    r_label, r_comp, r_is_pruned, r_quant = _report_identity(report)
    r_path = r_comp[0] if r_comp is not None else None

    unique_entries: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for val in paired_speeds.values():
        if isinstance(val, dict) and id(val) not in seen_ids:
            seen_ids.add(id(val))
            unique_entries.append(val)

    # Priority 1: Exact `model_label == candidate_label` (or exact label dict key).
    if r_label is not None:
        for entry in unique_entries:
            e_label, _, _, _ = _entry_identity(entry)
            if e_label is not None and e_label == r_label:
                return entry
        direct = paired_speeds.get(r_label)
        if isinstance(direct, dict) and _quant_compatible(r_quant, direct):
            e_label, _, _, _ = _entry_identity(direct)
            if e_label is None or e_label == r_label:
                return direct

    # Priority 2: Exact composite `(normalized_model_path, quantize_bits, group_size)` match.
    if r_comp is not None:
        for lookup_key in (r_comp, _format_composite_key(r_comp)):
            direct = paired_speeds.get(lookup_key)
            if isinstance(direct, dict):
                return direct
        for entry in unique_entries:
            _, e_comp, _, _ = _entry_identity(entry)
            if e_comp is not None and e_comp == r_comp:
                return entry

    # Priority 3: Bare `model_path` / basename fallback ONLY for pruned checkpoints
    # (unique checkpoint directories), and never across conflicting `(bits, group_size)`.
    if r_is_pruned and r_path is not None:
        r_base = Path(r_path).name
        for entry in unique_entries:
            _, e_comp, e_is_pruned, _ = _entry_identity(entry)
            if not _quant_compatible(r_quant, entry):
                continue
            e_path = e_comp[0] if e_comp is not None else None
            if e_path is None:
                continue
            if not e_is_pruned and isinstance(entry.get("candidate_metadata"), dict):
                continue
            if e_path == r_path or (r_base and Path(e_path).name == r_base):
                return entry
        for k in (r_path, r_base):
            if k and k in paired_speeds:
                cand = paired_speeds[k]
                if isinstance(cand, dict) and _quant_compatible(r_quant, cand):
                    return cand

    # Priority 4: Explicit `run_name` / `_source_stem` match when entry has no conflicting quant spec.
    for raw_name in (report.get("run_name"), report.get("_source_stem")):
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        name = raw_name.strip()
        direct = paired_speeds.get(name)
        if isinstance(direct, dict) and _quant_compatible(r_quant, direct):
            e_label, _, _, _ = _entry_identity(direct)
            if e_label is None or r_label is None or e_label == r_label:
                return direct
        for entry in unique_entries:
            e_run = entry.get("run_name")
            if isinstance(e_run, str) and e_run.strip() == name and _quant_compatible(r_quant, entry):
                return entry

    return None


def _extract_paired_decode_delta_pct(entry: dict[str, Any] | None) -> float | None:
    if not isinstance(entry, dict):
        return None
    if "decode_delta_pct" in entry and entry["decode_delta_pct"] is not None:
        return float(entry["decode_delta_pct"])
    summary = entry.get("summary")
    if isinstance(summary, dict) and summary.get("decode_delta_pct") is not None:
        return float(summary["decode_delta_pct"])
    if "median_decode_speedup" in entry and entry["median_decode_speedup"] is not None:
        return (float(entry["median_decode_speedup"]) - 1.0) * 100.0
    return None


def _extract_paired_prefill_delta_pct(entry: dict[str, Any] | None) -> float | None:
    if not isinstance(entry, dict):
        return None
    if "prefill_delta_pct" in entry and entry["prefill_delta_pct"] is not None:
        return float(entry["prefill_delta_pct"])
    summary = entry.get("summary")
    if isinstance(summary, dict) and summary.get("prefill_delta_pct") is not None:
        return float(summary["prefill_delta_pct"])
    if "median_prefill_speedup" in entry and entry["median_prefill_speedup"] is not None:
        return (float(entry["median_prefill_speedup"]) - 1.0) * 100.0
    return None


def _compute_pareto_optimal_indices(
    rows: list[dict[str, Any]],
) -> set[int]:
    """Identify indices non-dominated on ``(weight_gb ↓, ppl ↓)``."""
    valid = [
        (idx, r["weight_gb"], r["ppl"])
        for idx, r in enumerate(rows)
        if r["weight_gb"] is not None and r["ppl"] is not None
    ]
    pareto: set[int] = set()
    for i, w_i, p_i in valid:
        dominated = False
        for j, w_j, p_j in valid:
            if i == j:
                continue
            if (w_j <= w_i and p_j <= p_i) and (w_j < w_i or p_j < p_i):
                dominated = True
                break
        if not dominated:
            pareto.add(i)
    return pareto


def _sort_key_for_row(row: dict[str, Any], sort_by: str, descending: bool) -> tuple[int, float]:
    val = row.get(sort_by)
    if val is None:
        return (1, 0.0)
    fval = float(val)
    return (0, -fval if descending else fval)


def render_pareto_markdown(
    reports: list[dict[str, Any]],
    paired_speeds: dict[Any, dict[str, Any]] | None = None,
    sort_by: str = "weight_gb",
    descending: bool = True,
) -> str:
    """Render a unified Memory-Quality-Speed Pareto Frontier Markdown table.

    Args:
        reports: List of Illmined evaluation report dictionaries.
        paired_speeds: Optional mapping from candidate label / composite key /
            run name to paired-speed benchmark dictionaries (from
            ``structural_pruning.eval.paired_speed``).
        sort_by: Metric key to sort rows by (``"weight_gb"``, ``"ppl"``,
            ``"hellaswag"``, or ``"none"`` to preserve input order).
        descending: Sort direction (default ``True`` so largest/baseline models
            appear first and progress toward smaller compressed models).
    """
    parsed_rows: list[dict[str, Any]] = []
    for report in reports:
        label = str(
            report.get("model_label")
            or report.get("run_name")
            or report.get("_source_stem")
            or "unknown"
        ).replace("|", "\\|")
        params = _extract_footprint_metric(report, "logical_params")
        weight_gb = _extract_footprint_metric(report, "weight_gb")
        kv_mb = _get_nested(report, "speed_memory", "kv_cache_mb_at_2k")
        ppl = _get_nested(report, "wikitext_ppl", "ppl")
        hs_pct = _get_nested(report, "hellaswag", "accuracy_pct")

        icl = report.get("fictional_icl")
        dev_recall = _get_nested(report, "fictional_icl", "dev_fact_recall")
        holdout_recall = _get_nested(report, "fictional_icl", "holdout_fact_recall")
        if dev_recall is None and isinstance(icl, dict) and report.get("fast_mode"):
            dev_recall = icl.get("overall_fact_recall")

        og = report.get("open_gen")
        if isinstance(og, dict) and og.get("num_prompts") is not None:
            og_loops_str = f"{int(og.get('degenerate_loop_count', 0))}/{int(og['num_prompts'])}"
        else:
            og_loops_str = "-"

        paired_entry = _find_paired_speed(report, paired_speeds)
        decode_delta_pct = _extract_paired_decode_delta_pct(paired_entry)
        prefill_delta_pct = _extract_paired_prefill_delta_pct(paired_entry)
        decode_iqr = None
        if isinstance(paired_entry, dict):
            summary = paired_entry.get("summary", paired_entry)
            if isinstance(summary, dict) and summary.get("decode_speedup_iqr") is not None:
                decode_iqr = float(summary["decode_speedup_iqr"])

        parsed_rows.append(
            {
                "label": label,
                "params": params,
                "weight_gb": float(weight_gb) if weight_gb is not None else None,
                "kv_mb": float(kv_mb) if kv_mb is not None else None,
                "ppl": float(ppl) if ppl is not None else None,
                "hellaswag": float(hs_pct) if hs_pct is not None else None,
                "icl_dev": float(dev_recall) if dev_recall is not None else None,
                "icl_holdout": float(holdout_recall) if holdout_recall is not None else None,
                "og_loops_str": og_loops_str,
                "paired_prefill_delta_pct": prefill_delta_pct,
                "paired_decode_delta_pct": decode_delta_pct,
                "paired_decode_iqr": decode_iqr,
            }
        )

    if sort_by and sort_by != "none":
        parsed_rows.sort(key=lambda r: _sort_key_for_row(r, sort_by, descending))

    pareto_indices = _compute_pareto_optimal_indices(parsed_rows)

    lines: list[str] = [
        "# Illmined Memory–Quality–Speed Pareto Frontier",
        "",
        "| Model / Config | Params | Weight GB | KV@2K MB | PPL (↓) | HellaSwag-500 (↑) | ICL Dev | ICL Holdout | Open-Gen Loops | Paired Prefill Δ% | Paired Decode Δ% |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for row in parsed_rows:
        prefill_str = (
            f"{row['paired_prefill_delta_pct']:+.1f}%"
            if row["paired_prefill_delta_pct"] is not None
            else "-"
        )
        decode_str = (
            f"{row['paired_decode_delta_pct']:+.1f}%"
            if row["paired_decode_delta_pct"] is not None
            else "-"
        )
        lines.append(
            f"| {row['label']} "
            f"| {_fmt_params(row['params'])} "
            f"| {_fmt_float(row['weight_gb'], 3)} "
            f"| {_fmt_float(row['kv_mb'], 2)} "
            f"| {_fmt_float(row['ppl'], 3)} "
            f"| {_fmt_float(row['hellaswag'], 2, '%')} "
            f"| {_fmt_pct_ratio(row['icl_dev'])} "
            f"| {_fmt_pct_ratio(row['icl_holdout'])} "
            f"| {row['og_loops_str']} "
            f"| {prefill_str} "
            f"| {decode_str} |"
        )
    lines.append("")

    if pareto_indices:
        frontier_labels = [parsed_rows[i]["label"] for i in sorted(pareto_indices)]
        lines.append(
            f"- **Weight–PPL Pareto Frontier (`Weight GB ↓, PPL ↓`)**: "
            + ", ".join(f"`{lbl}`" for lbl in frontier_labels)
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _load_report_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "_source_stem" not in data:
        data["_source_stem"] = p.stem
    return data


def _load_paired_speed_map(paths: Sequence[str | Path]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for raw_path in paths:
        p = Path(raw_path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        mapping[p.stem] = data
        cand_label, comp_key, is_pruned, _ = _entry_identity(data)
        if cand_label is not None:
            mapping[cand_label] = data
        if comp_key is not None:
            mapping[_format_composite_key(comp_key)] = data
            if is_pruned:
                cand_path = comp_key[0]
                mapping[cand_path] = data
                base = Path(cand_path).name
                if base:
                    mapping[base] = data
    return mapping


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render a unified Memory-Quality-Speed Pareto Frontier Markdown table "
            "from Illmined evaluation report JSONs and optional paired speed JSONs."
        )
    )
    parser.add_argument(
        "--reports",
        nargs="+",
        required=True,
        help="Paths to evaluation report JSON files.",
    )
    parser.add_argument(
        "--paired-speeds",
        nargs="*",
        default=None,
        help="Optional paths to paired speed benchmark JSON files.",
    )
    parser.add_argument(
        "--sort-by",
        type=str,
        choices=["weight_gb", "ppl", "hellaswag", "none"],
        default="weight_gb",
        help="Column to sort rows by (default: weight_gb).",
    )
    parser.add_argument(
        "--ascending",
        action="store_true",
        help="Sort ascending instead of descending.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional destination Markdown file path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> str:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    reports = [_load_report_json(p) for p in args.reports]
    paired_map = _load_paired_speed_map(args.paired_speeds or [])
    markdown = render_pareto_markdown(
        reports=reports,
        paired_speeds=paired_map if paired_map else None,
        sort_by=args.sort_by,
        descending=not args.ascending,
    )

    print(markdown, flush=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
        print(f"[Illmined Pareto] Saved Markdown table: {out_path}", flush=True)

    return markdown


if __name__ == "__main__":
    main()
