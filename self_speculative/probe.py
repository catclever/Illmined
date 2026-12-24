"""M2 Max Physics Probe for Self-Speculative Block-Skip Decoding.

Measures on live Apple Silicon Metal hardware:
  1. Parallel verification latency curve ``beta(K) = T_verify(K + 1) / T_target(1)``
     across ``L = 1, 2, 3, 4, 5, 6, 8, 10`` on a realistic 256-token prefilled KV cache.
  2. Single-step draft cost ``c_draft = T_draft(1) / T_target(1)``, acceptance rate
     ``alpha``, analytical ``predicted_speedup``, and end-to-end wall-clock ``tok/s``
     across a curated matrix of MLP-only, Deep-MLP, and Full-Layer skip masks on a
     4-prompt multi-domain suite (Python code, technical writing, reasoning, and
     Fictional ICL retrieval).
  3. Strict 100% Bit-Identical greedy verification against ``generate_standard_greedy``.

All ``mlx`` / ``mlx_lm`` imports are strictly lazy inside runtime functions so
pure helper functions and report rendering can be tested on CPU.

Example CLI usage:
    .venv/bin/python -m self_speculative.probe \
        --model Qwen/Qwen3-8B --quantize-bits 4 --group-size 64 \
        --draft-tokens 4 --max-tokens 96 \
        --output-dir self_speculative/outputs/probe
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from structural_pruning.eval.fictional_icl import (
    FICTIONAL_ICL_CASES,
    apply_chat_template_safe,
)

from .engine import (
    GenerationStats,
    forward_qwen3_with_skip,
    generate_self_speculative,
    generate_standard_greedy,
    load_qwen3_for_speculative,
)
from .skip_spec import SkipSpec, expected_tokens_per_cycle, predicted_speedup

DEFAULT_VERIFY_LENGTHS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10)

_PREFILL_SEED_TEXT = (
    "Apple Silicon unified memory allows CPU and GPU to share a single high-bandwidth "
    "memory pool. During autoregressive decoding of 4-bit quantized transformers, each "
    "single-token step reads all active layer weights from memory while using only a small "
    "fraction of peak matrix compute. Parallel verification of K+1 speculative tokens "
    "amortizes weight reads across multiple sequence positions, making lossless "
    "self-speculative block skipping viable whenever draft cost is low and acceptance "
    "probability stays high. "
)


def build_default_probe_candidates(
    num_layers: int,
    model_name: str = "",
) -> list[tuple[str, SkipSpec]]:
    """Construct the curated matrix of MLP-only, Deep-MLP, and Full-Layer SkipSpecs."""
    # Scale protection bounds gracefully if run on smaller test models (e.g., 4-28 layers).
    p_first_std = min(4, max(1, num_layers // 8))
    p_first_deep = min(6, max(1, num_layers // 6))
    p_last = min(2, max(1, num_layers // 16))
    if p_first_std + p_last >= num_layers:
        p_first_std = 1
        p_last = 0
    if p_first_deep + p_last >= num_layers:
        p_first_deep = 1
        p_last = 0

    return [
        (
            "mlp_skip_30",
            SkipSpec.uniform_middle_mlp_skip(
                num_layers, 0.30, protect_first=p_first_std, protect_last=p_last, model_name=model_name
            ),
        ),
        (
            "mlp_skip_45",
            SkipSpec.uniform_middle_mlp_skip(
                num_layers, 0.45, protect_first=p_first_std, protect_last=p_last, model_name=model_name
            ),
        ),
        (
            "mlp_skip_60",
            SkipSpec.uniform_middle_mlp_skip(
                num_layers, 0.60, protect_first=p_first_std, protect_last=p_last, model_name=model_name
            ),
        ),
        (
            "mlp_skip_70",
            SkipSpec.uniform_middle_mlp_skip(
                num_layers, 0.70, protect_first=p_first_std, protect_last=p_last, model_name=model_name
            ),
        ),
        (
            "deep_mlp_skip_45",
            SkipSpec.deep_middle_mlp_skip(
                num_layers, 0.45, protect_first=p_first_deep, protect_last=p_last, model_name=model_name
            ),
        ),
        (
            "deep_mlp_skip_60",
            SkipSpec.deep_middle_mlp_skip(
                num_layers, 0.60, protect_first=p_first_deep, protect_last=p_last, model_name=model_name
            ),
        ),
        (
            "layer_skip_25",
            SkipSpec.uniform_middle_layer_skip(
                num_layers, 0.25, protect_first=p_first_std, protect_last=p_last, model_name=model_name
            ),
        ),
        (
            "layer_skip_40",
            SkipSpec.uniform_middle_layer_skip(
                num_layers, 0.40, protect_first=p_first_std, protect_last=p_last, model_name=model_name
            ),
        ),
        (
            "layer_skip_50",
            SkipSpec.uniform_middle_layer_skip(
                num_layers, 0.50, protect_first=p_first_std, protect_last=p_last, model_name=model_name
            ),
        ),
    ]


def build_probe_prompts(tokenizer: Any) -> list[dict[str, Any]]:
    """Build the 4-domain ChatML prompt suite (with ``enable_thinking=False``)."""
    icl_case = FICTIONAL_ICL_CASES[0]  # zeta_crystal_plague
    icl_q = icl_case["questions"][1]["question"]
    icl_user = (
        f"请仔细阅读以下短文，并仅根据短文内容简明准确地回答问题：\n\n"
        f"{icl_case['passage']}\n\n"
        f"问题：{icl_q}"
    )

    raw_items = [
        (
            "python_code",
            "Write a clean, production-ready Python class `TokenBucketRateLimiter` "
            "with type hints, docstrings, a `capacity: float`, `refill_rate: float`, "
            "and an `allow(tokens: float = 1.0, now: float | None = None) -> bool` method.",
        ),
        (
            "tech_writing",
            "Explain in clear technical prose why single-token LLM decoding on Apple Silicon "
            "is memory-bandwidth bound while multi-token verification sits on a latency plateau.",
        ),
        (
            "reasoning",
            "A workshop produces 18 widgets per hour on Machine A and 27 widgets per hour "
            "on Machine B. Machine A starts at 08:00 and Machine B joins at 10:00. "
            "At what exact time will they have produced 252 widgets in total? "
            "Show concise step-by-step arithmetic.",
        ),
        (
            "fictional_icl",
            icl_user,
        ),
    ]

    prompts: list[dict[str, Any]] = []
    for prompt_id, user_text in raw_items:
        messages = [
            {
                "role": "system",
                "content": "You are a concise, precise assistant. Answer directly without preamble.",
            },
            {"role": "user", "content": user_text},
        ]
        formatted = apply_chat_template_safe(
            tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(
            {
                "prompt_id": prompt_id,
                "prompt_text": formatted,
            }
        )
    return prompts


def _encode_prompt(tokenizer: Any, prompt_text: str) -> list[int]:
    bos_token = getattr(tokenizer, "bos_token", None)
    add_special = bos_token is None or not prompt_text.startswith(bos_token)
    try:
        ids = list(tokenizer.encode(prompt_text, add_special_tokens=add_special))
    except TypeError:
        ids = list(tokenizer.encode(prompt_text))
    if not ids:
        raise ValueError("Encoded probe prompt is empty")
    return [int(t) for t in ids]


def _build_fixed_length_prompt(tokenizer: Any, target_len: int) -> list[int]:
    base_ids = _encode_prompt(tokenizer, _PREFILL_SEED_TEXT)
    if not base_ids:
        raise ValueError("Seed text produced zero tokens")
    repeated: list[int] = []
    while len(repeated) < target_len:
        repeated.extend(base_ids)
    return repeated[:target_len]


def _summarize_ms(times_s: Sequence[float]) -> dict[str, Any]:
    ms = np.asarray(times_s, dtype=np.float64) * 1000.0
    p25, med, p75 = np.percentile(ms, [25.0, 50.0, 75.0])
    return {
        "median_ms": float(med),
        "p25_ms": float(p25),
        "p75_ms": float(p75),
        "iqr_ms": float(p75 - p25),
        "samples_ms": [float(x) for x in ms],
    }


def _make_prefilled_cache(
    model: Any,
    prefill_ids: Sequence[int],
    prefill_step_size: int = 512,
) -> Any:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    pos = 0
    logits = None
    while pos < len(prefill_ids):
        chunk = list(prefill_ids[pos : pos + prefill_step_size])
        x = mx.array([chunk], dtype=mx.int32)
        logits = forward_qwen3_with_skip(model, x, cache=cache, skip_spec=None)
        mx.eval(logits)
        pos += len(chunk)
    del logits
    return cache


def measure_verify_latency_curve(
    model: Any,
    tokenizer: Any,
    lengths: Sequence[int] = DEFAULT_VERIFY_LENGTHS,
    prefill_len: int = 256,
    warmup: int = 3,
    repeats: int = 9,
) -> dict[str, Any]:
    """Measure median forward latency ``T(L)`` and ``beta(K) = T(K+1) / T(1)``."""
    import mlx.core as mx

    sorted_lengths = sorted({int(x) for x in lengths} | {1})
    prefill_ids = _build_fixed_length_prompt(tokenizer, prefill_len)
    cache = _make_prefilled_cache(model, prefill_ids)

    raw_results: dict[int, dict[str, Any]] = {}
    for seq_len in sorted_lengths:
        inp = mx.array([prefill_ids[:seq_len]], dtype=mx.int32)
        # Warmup iterations
        for _ in range(warmup):
            logits = forward_qwen3_with_skip(model, inp, cache=cache, skip_spec=None)
            mx.eval(logits)
            for c in cache:
                c.trim(seq_len)

        samples_s: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            logits = forward_qwen3_with_skip(model, inp, cache=cache, skip_spec=None)
            mx.eval(logits)
            t1 = time.perf_counter()
            samples_s.append(t1 - t0)
            for c in cache:
                c.trim(seq_len)

        raw_results[seq_len] = _summarize_ms(samples_s)

    t1_median_ms = raw_results[1]["median_ms"]
    entries: list[dict[str, Any]] = []
    for seq_len in sorted_lengths:
        stats = raw_results[seq_len]
        beta = stats["median_ms"] / t1_median_ms if t1_median_ms > 0.0 else 0.0
        entries.append(
            {
                "L": seq_len,
                "K": seq_len - 1,
                "median_ms": stats["median_ms"],
                "p25_ms": stats["p25_ms"],
                "p75_ms": stats["p75_ms"],
                "iqr_ms": stats["iqr_ms"],
                "beta": float(beta),
            }
        )

    del cache
    mx.clear_cache()

    return {
        "prefill_len": prefill_len,
        "warmup": warmup,
        "repeats": repeats,
        "t1_median_ms": float(t1_median_ms),
        "curve": entries,
    }


def measure_draft_step_latency(
    model: Any,
    prefill_ids: Sequence[int],
    skip_spec: SkipSpec,
    t1_median_ms: float,
    warmup: int = 3,
    repeats: int = 9,
) -> dict[str, Any]:
    """Measure single-step (L=1) draft forward latency and relative cost ``c_draft``."""
    import mlx.core as mx

    cache = _make_prefilled_cache(model, prefill_ids)
    inp = mx.array([[prefill_ids[-1]]], dtype=mx.int32)
    active_attn = skip_spec.active_attn_layers

    for _ in range(warmup):
        logits = forward_qwen3_with_skip(model, inp, cache=cache, skip_spec=skip_spec)
        mx.eval(logits)
        for idx in active_attn:
            cache[idx].trim(1)

    samples_s: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        logits = forward_qwen3_with_skip(model, inp, cache=cache, skip_spec=skip_spec)
        mx.eval(logits)
        t1 = time.perf_counter()
        samples_s.append(t1 - t0)
        for idx in active_attn:
            cache[idx].trim(1)

    stats = _summarize_ms(samples_s)
    c_draft = stats["median_ms"] / t1_median_ms if t1_median_ms > 0.0 else 0.0

    del cache
    mx.clear_cache()

    return {
        "median_ms": stats["median_ms"],
        "p25_ms": stats["p25_ms"],
        "p75_ms": stats["p75_ms"],
        "iqr_ms": stats["iqr_ms"],
        "c_draft": float(c_draft),
    }


def _find_first_mismatch(base_ids: Sequence[int], cand_ids: Sequence[int]) -> int | None:
    min_len = min(len(base_ids), len(cand_ids))
    for i in range(min_len):
        if int(base_ids[i]) != int(cand_ids[i]):
            return i
    if len(base_ids) != len(cand_ids):
        return min_len
    return None


def _aggregate_generation_stats(stats_list: Sequence[GenerationStats]) -> dict[str, Any]:
    total_decode_tokens = sum(max(0, s.generated_tokens - 1) for s in stats_list)
    total_decode_s = sum(s.decode_s for s in stats_list)
    total_cycles = sum(s.num_cycles for s in stats_list)
    total_draft = sum(s.total_draft_tokens for s in stats_list)
    total_accepted = sum(s.total_accepted_tokens for s in stats_list)
    total_early_stops = sum(s.early_stop_count for s in stats_list)

    decode_tok_s = (
        float(total_decode_tokens) / total_decode_s
        if total_decode_s > 0.0 and total_decode_tokens > 0
        else 0.0
    )
    alpha = float(total_accepted) / float(total_draft) if total_draft > 0 else 0.0
    mean_accepted = float(total_accepted) / float(total_cycles) if total_cycles > 0 else 0.0
    mean_draft_len = float(total_draft) / float(total_cycles) if total_cycles > 0 else 0.0

    return {
        "total_generated_tokens": int(sum(s.generated_tokens for s in stats_list)),
        "total_decode_tokens": int(total_decode_tokens),
        "total_decode_s": float(total_decode_s),
        "decode_tok_s": float(decode_tok_s),
        "num_cycles": int(total_cycles),
        "total_draft_tokens": int(total_draft),
        "total_accepted_tokens": int(total_accepted),
        "alpha": float(alpha),
        "mean_accepted": float(mean_accepted),
        "mean_tokens_per_cycle": float(1.0 + mean_accepted),
        "mean_draft_len": float(mean_draft_len),
        "early_stop_count": int(total_early_stops),
    }


def run_physics_probe(
    model: Any,
    tokenizer: Any,
    model_metadata: dict[str, Any],
    *,
    num_draft_tokens: int = 4,
    max_tokens: int = 96,
    prefill_len: int = 256,
    repeats: int = 9,
    confidence_threshold: float = 0.0,
    verify_lengths: Sequence[int] = DEFAULT_VERIFY_LENGTHS,
    candidates: Sequence[tuple[str, SkipSpec]] | None = None,
) -> dict[str, Any]:
    """Execute the full M2 Max physics probe and return a structured results dict."""
    num_layers = len(model.model.layers)
    model_label = str(model_metadata.get("model_label", model_metadata.get("model_path", "")))

    effective_lengths = sorted({int(x) for x in verify_lengths} | {1, num_draft_tokens + 1})
    print(
        f"[Probe] 1/3 Measuring verify latency curve beta(K) for L={effective_lengths} "
        f"(prefill_len={prefill_len}, repeats={repeats})...",
        flush=True,
    )
    verify_curve = measure_verify_latency_curve(
        model=model,
        tokenizer=tokenizer,
        lengths=effective_lengths,
        prefill_len=prefill_len,
        warmup=3,
        repeats=repeats,
    )
    t1_median_ms = verify_curve["t1_median_ms"]
    beta_by_k = {int(row["K"]): float(row["beta"]) for row in verify_curve["curve"]}
    beta_k = beta_by_k[num_draft_tokens]

    # Build 4-prompt evaluation suite
    prompt_specs = build_probe_prompts(tokenizer)
    encoded_prompts = [
        {
            "prompt_id": p["prompt_id"],
            "prompt_ids": _encode_prompt(tokenizer, p["prompt_text"]),
        }
        for p in prompt_specs
    ]

    # Warmup once before baseline timings
    print("[Probe] 2/3 Running standard greedy baseline across 4 prompts...", flush=True)
    _ = generate_standard_greedy(
        model, tokenizer, encoded_prompts[0]["prompt_ids"], max_tokens=16
    )

    baseline_stats: list[GenerationStats] = []
    baseline_per_prompt: dict[str, dict[str, Any]] = {}
    for item in encoded_prompts:
        st = generate_standard_greedy(
            model,
            tokenizer,
            item["prompt_ids"],
            max_tokens=max_tokens,
        )
        baseline_stats.append(st)
        baseline_per_prompt[item["prompt_id"]] = {
            "prompt_tokens": st.prompt_tokens,
            "generated_tokens": st.generated_tokens,
            "prefill_s": st.prefill_s,
            "decode_s": st.decode_s,
            "decode_tok_s": st.decode_tok_s,
            "emitted_token_ids": st.emitted_token_ids,
        }
    baseline_agg = _aggregate_generation_stats(baseline_stats)
    base_decode_tok_s = baseline_agg["decode_tok_s"]

    print(
        f"[Probe] Baseline greedy decode: {base_decode_tok_s:.2f} tok/s "
        f"(T1={t1_median_ms:.2f} ms, beta(K={num_draft_tokens})={beta_k:.3f})",
        flush=True,
    )

    cand_list = (
        list(candidates)
        if candidates is not None
        else build_default_probe_candidates(num_layers, model_name=model_label)
    )
    prefill_ids = _build_fixed_length_prompt(tokenizer, prefill_len)

    print(
        f"[Probe] 3/3 Evaluating {len(cand_list)} SkipSpec candidates "
        f"(K={num_draft_tokens}, max_tokens={max_tokens}, tau={confidence_threshold})...",
        flush=True,
    )

    candidate_results: list[dict[str, Any]] = []
    all_bit_identical = True

    for name, spec in cand_list:
        draft_timing = measure_draft_step_latency(
            model=model,
            prefill_ids=prefill_ids,
            skip_spec=spec,
            t1_median_ms=t1_median_ms,
            warmup=3,
            repeats=repeats,
        )
        c_draft = draft_timing["c_draft"]

        spec_stats_list: list[GenerationStats] = []
        per_prompt_rows: list[dict[str, Any]] = []
        cand_bit_identical = True

        for item in encoded_prompts:
            pid = item["prompt_id"]
            st = generate_self_speculative(
                model,
                tokenizer,
                item["prompt_ids"],
                spec,
                num_draft_tokens=num_draft_tokens,
                max_tokens=max_tokens,
                temperature=0.0,
                confidence_threshold=confidence_threshold,
                verify_cache_invariant=True,
            )
            spec_stats_list.append(st)

            base_ids = baseline_per_prompt[pid]["emitted_token_ids"]
            mismatch_idx = _find_first_mismatch(base_ids, st.emitted_token_ids)
            is_exact = mismatch_idx is None
            if not is_exact:
                cand_bit_identical = False
                all_bit_identical = False

            base_p_tok_s = baseline_per_prompt[pid]["decode_tok_s"]
            per_prompt_rows.append(
                {
                    "prompt_id": pid,
                    "generated_tokens": st.generated_tokens,
                    "decode_s": st.decode_s,
                    "decode_tok_s": st.decode_tok_s,
                    "speedup_vs_baseline": (
                        st.decode_tok_s / base_p_tok_s if base_p_tok_s > 0.0 else 0.0
                    ),
                    "alpha": st.acceptance_rate,
                    "mean_accepted": st.mean_accepted_per_cycle,
                    "mean_draft_len": st.mean_draft_len,
                    "early_stop_count": st.early_stop_count,
                    "bit_identical": is_exact,
                    "first_mismatch_idx": mismatch_idx,
                }
            )

        agg = _aggregate_generation_stats(spec_stats_list)
        alpha = agg["alpha"]
        eff_k = num_draft_tokens
        pred_speedup = predicted_speedup(alpha, eff_k, c_draft, beta_k)
        pred_tok_per_cycle = expected_tokens_per_cycle(alpha, eff_k)
        measured_speedup = (
            agg["decode_tok_s"] / base_decode_tok_s if base_decode_tok_s > 0.0 else 0.0
        )

        row = {
            "name": name,
            "skip_spec": spec.to_dict(),
            "attn_skip_ratio": spec.attn_skip_ratio,
            "mlp_skip_ratio": spec.mlp_skip_ratio,
            "est_weight_skip_ratio": spec.estimated_weight_skip_ratio(),
            "draft_latency_ms": draft_timing["median_ms"],
            "c_draft": c_draft,
            "beta_k": beta_k,
            "alpha": alpha,
            "mean_accepted": agg["mean_accepted"],
            "mean_tokens_per_cycle": agg["mean_tokens_per_cycle"],
            "mean_draft_len": agg["mean_draft_len"],
            "early_stop_count": agg["early_stop_count"],
            "predicted_tokens_per_cycle": pred_tok_per_cycle,
            "predicted_speedup": pred_speedup,
            "measured_decode_tok_s": agg["decode_tok_s"],
            "measured_speedup": measured_speedup,
            "bit_identical_all": cand_bit_identical,
            "per_prompt": per_prompt_rows,
        }
        candidate_results.append(row)

        print(
            f"  - {name:18s} | c_draft={c_draft:.3f} | alpha={alpha:.3f} | "
            f"mean_acc={agg['mean_accepted']:.2f} | pred={pred_speedup:.3f}x | "
            f"meas={agg['decode_tok_s']:.2f} tok/s ({measured_speedup:.3f}x) | "
            f"bit_exact={'PASS' if cand_bit_identical else 'FAIL'}",
            flush=True,
        )

    return {
        "schema_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "model": model_metadata,
        "probe_config": {
            "num_draft_tokens": num_draft_tokens,
            "max_tokens": max_tokens,
            "prefill_len": prefill_len,
            "repeats": repeats,
            "confidence_threshold": confidence_threshold,
            "prompts": [p["prompt_id"] for p in encoded_prompts],
        },
        "verify_latency_curve": verify_curve,
        "baseline": {
            "decode_tok_s": base_decode_tok_s,
            "total_decode_tokens": baseline_agg["total_decode_tokens"],
            "total_decode_s": baseline_agg["total_decode_s"],
            "per_prompt": {
                pid: {k: v for k, v in pdata.items() if k != "emitted_token_ids"}
                for pid, pdata in baseline_per_prompt.items()
            },
        },
        "all_bit_identical": all_bit_identical,
        "candidates": candidate_results,
    }


def render_probe_markdown(results: dict[str, Any]) -> str:
    """Render a concise, human-readable Markdown report for a physics probe run."""
    model_info = results["model"]
    cfg = results["probe_config"]
    curve = results["verify_latency_curve"]
    base = results["baseline"]
    candidates = results["candidates"]

    lines: list[str] = [
        f"# Self-Speculative M2 Max Physics Probe: {model_info.get('model_label', model_info.get('model_path', ''))}",
        "",
        f"- **Timestamp (UTC)**: `{results['timestamp_utc']}`",
        f"- **Num Layers**: `{model_info.get('num_layers')}`",
        f"- **Draft Tokens (K)**: `{cfg['num_draft_tokens']}` | **Max Tokens**: `{cfg['max_tokens']}` | **Confidence Threshold**: `{cfg['confidence_threshold']}`",
        f"- **Baseline Greedy Decode**: `{base['decode_tok_s']:.2f} tok/s` (`T1 = {curve['t1_median_ms']:.2f} ms`)",
        f"- **All Candidates 100% Bit-Identical**: `{'PASS' if results['all_bit_identical'] else 'FAIL'}`",
        "",
        "## 1. Parallel Verify Latency Curve `beta(K) = T(K+1) / T(1)`",
        "",
        "| L (tokens) | K (drafts) | Median (ms) | IQR (ms) | beta(K) = T(L)/T(1) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in curve["curve"]:
        lines.append(
            f"| {row['L']} | {row['K']} | {row['median_ms']:.2f} | "
            f"{row['iqr_ms']:.2f} | {row['beta']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Skip Strategy & Ratio Matrix",
            "",
            "| Candidate | Attn Skip | MLP Skip | Est Wt Skip | c_draft | alpha | Mean Acc | Pred Speedup | Meas tok/s | Meas Speedup | Bit-Exact |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for cand in candidates:
        status = "PASS" if cand["bit_identical_all"] else "FAIL"
        lines.append(
            f"| `{cand['name']}` | {cand['attn_skip_ratio']*100:.1f}% | "
            f"{cand['mlp_skip_ratio']*100:.1f}% | {cand['est_weight_skip_ratio']*100:.1f}% | "
            f"{cand['c_draft']:.3f} | {cand['alpha']:.3f} | {cand['mean_accepted']:.2f} | "
            f"{cand['predicted_speedup']:.3f}x | {cand['measured_decode_tok_s']:.2f} | "
            f"**{cand['measured_speedup']:.3f}x** | {status} |"
        )

    lines.extend(["", "## 3. Per-Prompt Speedup Breakdown", ""])
    prompt_ids = cfg["prompts"]
    header = "| Candidate | " + " | ".join(prompt_ids) + " |"
    sep = "|---|" + "|".join(["---:"] * len(prompt_ids)) + "|"
    lines.extend([header, sep])
    for cand in candidates:
        by_pid = {p["prompt_id"]: p for p in cand["per_prompt"]}
        cells = [
            f"{by_pid[pid]['speedup_vs_baseline']:.2f}x (a={by_pid[pid]['alpha']:.2f})"
            for pid in prompt_ids
        ]
        lines.append(f"| `{cand['name']}` | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def save_probe_report(
    results: dict[str, Any],
    output_dir: str | Path,
    run_name: str,
) -> tuple[Path, Path]:
    """Save probe results as JSON and Markdown files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{run_name}.json"
    md_path = out_dir / f"{run_name}.md"

    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_probe_markdown(results), encoding="utf-8")
    return json_path, md_path


def _default_run_name(model_path: str, quantize_bits: int | None, k: int) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_path.strip("/")).strip("_").lower()
    q_tag = f"q{quantize_bits}" if quantize_bits is not None else "bf16"
    return f"probe_{slug}_{q_tag}_k{k}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M2 Max Physics Probe for Lossless Self-Speculative Block-Skip Decoding."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="HF repo ID, local MLX model directory, or Milestone 1 pruned checkpoint path.",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        default=4,
        help="Affine quantization bits (default: 4; pass 0 for BF16).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        help="Affine quantization group size (default: 64).",
    )
    parser.add_argument(
        "--draft-tokens",
        "-k",
        type=int,
        default=4,
        help="Number of draft tokens K per speculative cycle (default: 4).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=96,
        help="Maximum tokens generated per prompt (default: 96).",
    )
    parser.add_argument(
        "--prefill-len",
        type=int,
        default=256,
        help="Prefilled KV cache length for micro-latency measurements (default: 256).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=9,
        help="Number of timed repetitions per micro-latency measurement (default: 9).",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help="Optional draft confidence early-stop threshold tau in [0, 1] (default: 0.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="self_speculative/outputs/probe",
        help="Directory to write JSON and Markdown probe reports.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional output filename stem (without extension).",
    )
    parser.add_argument(
        "--no-strict-bit-exact",
        action="store_true",
        help="Do not raise AssertionError if any candidate diverges from greedy baseline.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    q_bits = None if args.quantize_bits == 0 else int(args.quantize_bits)
    print(
        f"[Probe] Loading model={args.model} (quantize_bits={q_bits}, group_size={args.group_size})...",
        flush=True,
    )
    model, tokenizer, metadata = load_qwen3_for_speculative(
        model_path=args.model,
        quantize_bits=q_bits,
        group_size=args.group_size,
    )

    results = run_physics_probe(
        model=model,
        tokenizer=tokenizer,
        model_metadata=metadata,
        num_draft_tokens=args.draft_tokens,
        max_tokens=args.max_tokens,
        prefill_len=args.prefill_len,
        repeats=args.repeats,
        confidence_threshold=args.confidence_threshold,
    )

    run_name = args.run_name or _default_run_name(
        args.model, metadata.get("quantize_bits"), args.draft_tokens
    )
    json_path, md_path = save_probe_report(results, args.output_dir, run_name)
    print("\n" + md_path.read_text(encoding="utf-8"), flush=True)
    print(f"[Probe] Saved JSON report: {json_path}", flush=True)
    print(f"[Probe] Saved Markdown report: {md_path}", flush=True)

    if not args.no_strict_bit_exact and not results["all_bit_identical"]:
        raise AssertionError(
            "Bit-identical verification failed for one or more candidates! "
            f"Inspect {json_path} for mismatch coordinates."
        )
    return results


if __name__ == "__main__":
    main()
