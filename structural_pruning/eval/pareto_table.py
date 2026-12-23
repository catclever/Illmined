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


def _candidate_keys_for_report(report: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for raw in (
        report.get("run_name"),
        report.get("_source_stem"),
        report.get("model_label"),
        _get_nested(report, "metadata", "model_path"),
    ):
        if isinstance(raw, str) and raw.strip():
            s = raw.strip()
            if s not in keys:
                keys.append(s)
            base_name = Path(s).name
            if base_name and base_name not in keys:
                keys.append(base_name)
    return keys


def _find_paired_speed(
    report: dict[str, Any],
    paired_speeds: dict[str, dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if not paired_speeds:
        return None

    cand_keys = _candidate_keys_for_report(report)
    for k in cand_keys:
        if k in paired_speeds:
            return paired_speeds[k]

    cand_key_set = set(cand_keys)
    for entry in paired_speeds.values():
        if not isinstance(entry, dict):
            continue
        for field in ("candidate_label", "candidate_path", "run_name"):
            val = entry.get(field)
            if isinstance(val, str) and val.strip():
                s = val.strip()
                if s in cand_key_set or Path(s).name in cand_key_set:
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
    paired_speeds: dict[str, dict[str, Any]] | None = None,
    sort_by: str = "weight_gb",
    descending: bool = True,
) -> str:
    """Render a unified Memory-Quality-Speed Pareto Frontier Markdown table.

    Args:
        reports: List of Illmined evaluation report dictionaries.
        paired_speeds: Optional mapping from run label/name/path to paired-speed
            benchmark dictionaries (from ``structural_pruning.eval.paired_speed``).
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
                "paired_decode_delta_pct": decode_delta_pct,
                "paired_prefill_delta_pct": prefill_delta_pct,
                "paired_decode_iqr": decode_iqr,
            }
        )

    if sort_by and sort_by != "none":
        parsed_rows.sort(key=lambda r: _sort_key_for_row(r, sort_by, descending))

    pareto_indices = _compute_pareto_optimal_indices(parsed_rows)

    lines: list[str] = [
        "# Illmined Memory–Quality–Speed Pareto Frontier",
        "",
        "| Model / Config | Params | Weight GB | KV@2K MB | PPL (↓) | HellaSwag-500 (↑) | ICL Dev | ICL Holdout | Open-Gen Loops | Paired Decode Δ% |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for row in parsed_rows:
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
        for field in ("candidate_label", "candidate_path"):
            val = data.get(field)
            if isinstance(val, str) and val.strip():
                mapping[val.strip()] = data
                base = Path(val.strip()).name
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
