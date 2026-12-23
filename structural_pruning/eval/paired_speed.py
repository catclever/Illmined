"""Same-process interleaved paired speed benchmark (ABBA thermal-drift cancellation).

Standalone single-model speed benchmarks on Apple Silicon UMA suffer from
thermal throttling and GPU clock frequency drift across separate processes.
By loading both ``baseline`` and ``candidate`` models in the same process and
alternating execution order across trials (``even: baseline -> candidate``,
``odd: candidate -> baseline``) while taking per-trial paired ratios
``cand_i / base_i``, common-mode thermal/clock drift cancels out algebraically.

All statistics and Markdown rendering helpers sit at top level with ZERO
``mlx`` imports so they can be tested in CPU-only / sandboxed environments.

Example CLI usage:
    .venv/bin/python -m structural_pruning.eval.paired_speed \
        --baseline Qwen/Qwen3-1.7B --baseline-quantize-bits 4 \
        --candidate structural_pruning/outputs/pruned/qwen3_1.7b_3d_q4 \
        --trials 5 \
        --output structural_pruning/outputs/eval/paired_3d_vs_q4.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .benchmarks import _build_fixed_length_prompt_ids
from .runner import (
    SUPPORTED_GROUP_SIZES,
    SUPPORTED_QUANTIZE_BITS,
    load_model_and_tokenizer,
)


def _validate_positive_series(name: str, values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain strictly positive throughputs")
    return arr


def _series_quantiles(arr: np.ndarray) -> dict[str, Any]:
    p25, med, p75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median": float(med),
        "p25": float(p25),
        "p75": float(p75),
        "iqr": float(p75 - p25),
        "values": [float(x) for x in arr],
    }


def summarize_paired_trials_np(
    base_prefill_tok_s: Sequence[float],
    cand_prefill_tok_s: Sequence[float],
    base_decode_tok_s: Sequence[float],
    cand_decode_tok_s: Sequence[float],
) -> dict[str, Any]:
    """Compute robust median/IQR statistics and per-trial paired speedup ratios.

    Because each trial ``i`` pairs ``cand_i`` and ``base_i`` back-to-back in
    alternating ABBA order, any shared thermal clock scaling ``c_i`` cancels out
    exactly in the per-trial ratio ``(c_i * cand_true) / (c_i * base_true)``.
    """
    bp = _validate_positive_series("base_prefill_tok_s", base_prefill_tok_s)
    cp = _validate_positive_series("cand_prefill_tok_s", cand_prefill_tok_s)
    bd = _validate_positive_series("base_decode_tok_s", base_decode_tok_s)
    cd = _validate_positive_series("cand_decode_tok_s", cand_decode_tok_s)

    n = int(bp.size)
    if not (cp.size == n and bd.size == n and cd.size == n):
        raise ValueError(
            "All paired throughput sequences must have equal length, got "
            f"base_prefill={bp.size}, cand_prefill={cp.size}, "
            f"base_decode={bd.size}, cand_decode={cd.size}"
        )

    bp_stats = _series_quantiles(bp)
    cp_stats = _series_quantiles(cp)
    bd_stats = _series_quantiles(bd)
    cd_stats = _series_quantiles(cd)

    prefill_ratios = cp / bp
    decode_ratios = cd / bd
    pr_stats = _series_quantiles(prefill_ratios)
    dr_stats = _series_quantiles(decode_ratios)

    median_prefill_speedup = pr_stats["median"]
    median_decode_speedup = dr_stats["median"]

    return {
        "num_trials": n,
        "median_prefill_speedup": median_prefill_speedup,
        "prefill_speedup_p25": pr_stats["p25"],
        "prefill_speedup_p75": pr_stats["p75"],
        "prefill_speedup_iqr": pr_stats["iqr"],
        "prefill_delta_pct": (median_prefill_speedup - 1.0) * 100.0,
        "median_decode_speedup": median_decode_speedup,
        "decode_speedup_p25": dr_stats["p25"],
        "decode_speedup_p75": dr_stats["p75"],
        "decode_speedup_iqr": dr_stats["iqr"],
        "decode_delta_pct": (median_decode_speedup - 1.0) * 100.0,
        "prefill_ratios": pr_stats["values"],
        "decode_ratios": dr_stats["values"],
        "baseline_prefill_median": bp_stats["median"],
        "baseline_prefill_p25": bp_stats["p25"],
        "baseline_prefill_p75": bp_stats["p75"],
        "baseline_prefill_iqr": bp_stats["iqr"],
        "candidate_prefill_median": cp_stats["median"],
        "candidate_prefill_p25": cp_stats["p25"],
        "candidate_prefill_p75": cp_stats["p75"],
        "candidate_prefill_iqr": cp_stats["iqr"],
        "baseline_decode_median": bd_stats["median"],
        "baseline_decode_p25": bd_stats["p25"],
        "baseline_decode_p75": bd_stats["p75"],
        "baseline_decode_iqr": bd_stats["iqr"],
        "candidate_decode_median": cd_stats["median"],
        "candidate_decode_p25": cd_stats["p25"],
        "candidate_decode_p75": cd_stats["p75"],
        "candidate_decode_iqr": cd_stats["iqr"],
        "baseline": {
            "prefill_tok_s": bp_stats,
            "decode_tok_s": bd_stats,
        },
        "candidate": {
            "prefill_tok_s": cp_stats,
            "decode_tok_s": cd_stats,
        },
    }


def render_paired_speed_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary for a paired speed benchmark report."""
    summary = report.get("summary", report)
    base_label = report.get("baseline_label", "baseline")
    cand_label = report.get("candidate_label", "candidate")
    num_trials = int(summary.get("num_trials", report.get("trials", 0)))
    prefill_tokens = report.get("prefill_tokens", 512)
    decode_tokens = report.get("decode_tokens", 128)
    ts = report.get("timestamp_utc", "n/a")

    lines = [
        "# Illmined Interleaved Paired Speed Benchmark",
        "",
        f"- **Timestamp (UTC)**: `{ts}`",
        f"- **Baseline**: `{base_label}`",
        f"- **Candidate**: `{cand_label}`",
        f"- **Protocol**: `ABBA` same-process alternation, `{num_trials}` trials, "
        f"`prefill={prefill_tokens}` tokens, `decode={decode_tokens}` tokens",
        "",
        "| Phase | Baseline Median (IQR) tok/s | Candidate Median (IQR) tok/s | Paired Speedup (IQR) | Paired Δ% |",
        "|---|---|---|---|---|",
        (
            f"| Prefill ({prefill_tokens} tok) "
            f"| {summary['baseline_prefill_median']:.1f} ({summary['baseline_prefill_iqr']:.1f}) "
            f"| {summary['candidate_prefill_median']:.1f} ({summary['candidate_prefill_iqr']:.1f}) "
            f"| {summary['median_prefill_speedup']:.3f}x ({summary['prefill_speedup_iqr']:.3f}x) "
            f"| {summary['prefill_delta_pct']:+.1f}% |"
        ),
        (
            f"| Decode ({decode_tokens} tok) "
            f"| {summary['baseline_decode_median']:.1f} ({summary['baseline_decode_iqr']:.1f}) "
            f"| {summary['candidate_decode_median']:.1f} ({summary['candidate_decode_iqr']:.1f}) "
            f"| {summary['median_decode_speedup']:.3f}x ({summary['decode_speedup_iqr']:.3f}x) "
            f"| {summary['decode_delta_pct']:+.1f}% |"
        ),
        "",
    ]

    trial_records = report.get("trial_records") or []
    if trial_records:
        lines.extend(
            [
                "## Per-Trial Paired Measurements",
                "",
                "| Trial | Order | Base Prefill | Cand Prefill | Prefill Ratio | Base Decode | Cand Decode | Decode Ratio |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for rec in trial_records:
            lines.append(
                f"| {rec['trial_idx']} | `{rec['order']}` "
                f"| {rec['base_prefill_tok_s']:.1f} | {rec['cand_prefill_tok_s']:.1f} "
                f"| {rec['prefill_ratio']:.3f}x "
                f"| {rec['base_decode_tok_s']:.1f} | {rec['cand_decode_tok_s']:.1f} "
                f"| {rec['decode_ratio']:.3f}x |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _measure_single_trial(
    model: Any,
    prompt_ids: Sequence[int],
    decode_tokens: int,
) -> tuple[float, float, float, float]:
    """Run one timed prefill + fixed-budget decode pass on an MLX model."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    prefill_len = len(prompt_ids)
    cache = make_prompt_cache(model)
    x = mx.array([list(prompt_ids)], dtype=mx.int32)

    t_pre = time.perf_counter()
    logits = model(x, cache=cache)
    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(next_tok)
    prefill_s = max(time.perf_counter() - t_pre, 1e-9)
    prefill_tok_s = prefill_len / prefill_s

    t_dec = time.perf_counter()
    for _ in range(decode_tokens):
        step_logits = model(next_tok[:, None], cache=cache)
        next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
        mx.eval(next_tok)
    decode_s = max(time.perf_counter() - t_dec, 1e-9)
    decode_tok_s = decode_tokens / decode_s

    del cache, logits, next_tok, x
    mx.clear_cache()
    return prefill_s, prefill_tok_s, decode_s, decode_tok_s


def run_paired_speed_benchmark(
    baseline_model_path: str,
    candidate_model_path: str,
    baseline_quantize_bits: int | None = None,
    baseline_group_size: int = 64,
    candidate_quantize_bits: int | None = None,
    candidate_group_size: int = 64,
    trials: int = 5,
    prefill_tokens: int = 512,
    decode_tokens: int = 128,
    warmup_decode_tokens: int = 16,
    candidate_label_override: str | None = None,
) -> dict[str, Any]:
    """Load both models into the same process and run ABBA interleaved speed trials."""
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if prefill_tokens <= 0:
        raise ValueError(f"prefill_tokens must be positive, got {prefill_tokens}")
    if decode_tokens <= 0:
        raise ValueError(f"decode_tokens must be positive, got {decode_tokens}")

    import mlx.core as mx

    t_start = time.perf_counter()
    base_model, base_tok, base_label, base_meta = load_model_and_tokenizer(
        model_path=baseline_model_path,
        quantize_bits=baseline_quantize_bits,
        group_size=baseline_group_size,
    )
    cand_model, cand_tok, cand_label, cand_meta = load_model_and_tokenizer(
        model_path=candidate_model_path,
        quantize_bits=candidate_quantize_bits,
        group_size=candidate_group_size,
    )
    if candidate_label_override:
        cand_label = candidate_label_override

    base_prompt_ids = _build_fixed_length_prompt_ids(base_tok, prefill_tokens)
    cand_prompt_ids = _build_fixed_length_prompt_ids(cand_tok, prefill_tokens)

    # Full warmup pass on both models so Metal shaders and graphs compile before timing.
    print(
        f"[Illmined Paired Speed] Warmup pass (prefill={prefill_tokens}, "
        f"warmup_decode={warmup_decode_tokens})...",
        flush=True,
    )
    _measure_single_trial(base_model, base_prompt_ids, warmup_decode_tokens)
    mx.clear_cache()
    _measure_single_trial(cand_model, cand_prompt_ids, warmup_decode_tokens)
    mx.clear_cache()

    base_prefill_list: list[float] = []
    cand_prefill_list: list[float] = []
    base_decode_list: list[float] = []
    cand_decode_list: list[float] = []
    trial_records: list[dict[str, Any]] = []

    for trial_idx in range(trials):
        if trial_idx % 2 == 0:
            order = "baseline_first"
            _, b_pre_tps, _, b_dec_tps = _measure_single_trial(
                base_model, base_prompt_ids, decode_tokens
            )
            mx.clear_cache()
            _, c_pre_tps, _, c_dec_tps = _measure_single_trial(
                cand_model, cand_prompt_ids, decode_tokens
            )
            mx.clear_cache()
        else:
            order = "candidate_first"
            _, c_pre_tps, _, c_dec_tps = _measure_single_trial(
                cand_model, cand_prompt_ids, decode_tokens
            )
            mx.clear_cache()
            _, b_pre_tps, _, b_dec_tps = _measure_single_trial(
                base_model, base_prompt_ids, decode_tokens
            )
            mx.clear_cache()

        base_prefill_list.append(b_pre_tps)
        cand_prefill_list.append(c_pre_tps)
        base_decode_list.append(b_dec_tps)
        cand_decode_list.append(c_dec_tps)

        p_ratio = c_pre_tps / b_pre_tps
        d_ratio = c_dec_tps / b_dec_tps
        trial_records.append(
            {
                "trial_idx": trial_idx,
                "order": order,
                "base_prefill_tok_s": b_pre_tps,
                "cand_prefill_tok_s": c_pre_tps,
                "prefill_ratio": p_ratio,
                "base_decode_tok_s": b_dec_tps,
                "cand_decode_tok_s": c_dec_tps,
                "decode_ratio": d_ratio,
            }
        )
        print(
            f"  [Trial {trial_idx + 1}/{trials} | {order}] "
            f"prefill: base={b_pre_tps:.1f}, cand={c_pre_tps:.1f} ({p_ratio:.3f}x) | "
            f"decode: base={b_dec_tps:.1f}, cand={c_dec_tps:.1f} ({d_ratio:.3f}x)",
            flush=True,
        )

    summary = summarize_paired_trials_np(
        base_prefill_tok_s=base_prefill_list,
        cand_prefill_tok_s=cand_prefill_list,
        base_decode_tok_s=base_decode_list,
        cand_decode_tok_s=cand_decode_list,
    )

    elapsed_s = time.perf_counter() - t_start
    return {
        "schema_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "baseline_path": baseline_model_path,
        "candidate_path": candidate_model_path,
        "baseline_label": base_label,
        "candidate_label": cand_label,
        "baseline_metadata": base_meta,
        "candidate_metadata": cand_meta,
        "trials": trials,
        "prefill_tokens": prefill_tokens,
        "decode_tokens": decode_tokens,
        "warmup_decode_tokens": warmup_decode_tokens,
        "elapsed_s": elapsed_s,
        "median_prefill_speedup": summary["median_prefill_speedup"],
        "prefill_speedup_iqr": summary["prefill_speedup_iqr"],
        "prefill_delta_pct": summary["prefill_delta_pct"],
        "median_decode_speedup": summary["median_decode_speedup"],
        "decode_speedup_iqr": summary["decode_speedup_iqr"],
        "decode_delta_pct": summary["decode_delta_pct"],
        "summary": summary,
        "trial_records": trial_records,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Same-process ABBA interleaved paired speed benchmark for comparing a "
            "candidate pruned/quantized model against a baseline on Apple Silicon."
        )
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default="Qwen/Qwen3-1.7B",
        help="Baseline HF model ID or local checkpoint path.",
    )
    parser.add_argument(
        "--baseline-quantize-bits",
        type=int,
        choices=list(SUPPORTED_QUANTIZE_BITS),
        default=None,
        help="Optional affine quantization bits for baseline (2, 3, 4, 6, or 8).",
    )
    parser.add_argument(
        "--baseline-group-size",
        type=int,
        choices=list(SUPPORTED_GROUP_SIZES),
        default=64,
        help="Quantization group size for baseline (32, 64, or 128; default: 64).",
    )
    parser.add_argument(
        "--candidate",
        type=str,
        required=True,
        help="Candidate HF model ID or local pruned checkpoint path.",
    )
    parser.add_argument(
        "--candidate-quantize-bits",
        type=int,
        choices=list(SUPPORTED_QUANTIZE_BITS),
        default=None,
        help="Optional affine quantization bits for candidate (2, 3, 4, 6, or 8).",
    )
    parser.add_argument(
        "--candidate-group-size",
        type=int,
        choices=list(SUPPORTED_GROUP_SIZES),
        default=64,
        help="Quantization group size for candidate (32, 64, or 128; default: 64).",
    )
    parser.add_argument(
        "--candidate-label",
        type=str,
        default=None,
        help="Optional display/matching label override for candidate model.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of interleaved ABBA trials (default: 5).",
    )
    parser.add_argument(
        "--prefill-tokens",
        type=int,
        default=512,
        help="Fixed prompt token count for prefill timing (default: 512).",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=128,
        help="Fixed decode token budget per trial (default: 128).",
    )
    parser.add_argument(
        "--warmup-decode-tokens",
        type=int,
        default=16,
        help="Warmup decode tokens run on both models before timing (default: 16).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output JSON file path (also saves paired Markdown next to it).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = run_paired_speed_benchmark(
        baseline_model_path=args.baseline,
        candidate_model_path=args.candidate,
        baseline_quantize_bits=args.baseline_quantize_bits,
        baseline_group_size=args.baseline_group_size,
        candidate_quantize_bits=args.candidate_quantize_bits,
        candidate_group_size=args.candidate_group_size,
        trials=args.trials,
        prefill_tokens=args.prefill_tokens,
        decode_tokens=args.decode_tokens,
        warmup_decode_tokens=args.warmup_decode_tokens,
        candidate_label_override=args.candidate_label,
    )

    markdown = render_paired_speed_markdown(report)
    print(markdown, flush=True)

    if args.output:
        out_json = Path(args.output)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        out_md = out_json.with_suffix(".md")
        out_md.write_text(markdown, encoding="utf-8")
        print(f"[Illmined Paired Speed] Saved JSON: {out_json}", flush=True)
        print(f"[Illmined Paired Speed] Saved Markdown: {out_md}", flush=True)

    return report


if __name__ == "__main__":
    main()
