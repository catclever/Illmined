"""MLX runtime benchmark executors for Illmined's 5-dimensional evaluation suite.

All ``mlx`` / ``mlx_lm`` imports are intentionally deferred inside runtime
functions so this module can be imported safely in non-Metal environments and
tested with mocks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from .fictional_icl import (
    FICTIONAL_ICL_CASES,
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WIKITEXT_PATH = _REPO_ROOT / "dynamic_sparsity" / "benchmark" / "data" / "wikitext_test.txt"
DEFAULT_HELLASWAG_PATH = _REPO_ROOT / "dynamic_sparsity" / "benchmark" / "data" / "hellaswag_val.jsonl"
DEFAULT_QUESTIONS_PATH = _REPO_ROOT / "dynamic_sparsity" / "benchmark" / "question.jsonl"

_SYNTHETIC_SPEED_SEED_TEXT = (
    "In unified memory systems on Apple Silicon, large language model inference alternates "
    "between compute-bound prompt prefill and memory-bandwidth-bound autoregressive decoding. "
    "Structural compression methods such as depth pruning, FFN width pruning, GQA head pruning, "
    "and affine weight quantization reduce both static model footprint and per-token memory traffic. "
)


def _encode_text(tokenizer: Any, text: str, add_special_tokens: bool | None = None) -> list[int]:
    if add_special_tokens is not None:
        try:
            return list(tokenizer.encode(text, add_special_tokens=add_special_tokens))
        except TypeError:
            pass
    return list(tokenizer.encode(text))


def _decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    try:
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(token_ids)


def _get_eos_token_ids(tokenizer: Any) -> set[int]:
    eos_ids: set[int] = set()
    multi = getattr(tokenizer, "eos_token_ids", None)
    if multi is not None:
        for tid in multi:
            if tid is not None:
                eos_ids.add(int(tid))
    single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(single, int):
        eos_ids.add(single)
    elif isinstance(single, (list, tuple, set)):
        for tid in single:
            if tid is not None:
                eos_ids.add(int(tid))
    return eos_ids


def _greedy_generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_tokens: int = 160,
    prefill_step_size: int = 512,
) -> tuple[str, list[int], dict[str, float]]:
    """Deterministic greedy decode using MLX KV cache."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    bos_token = getattr(tokenizer, "bos_token", None)
    add_special = bos_token is None or not prompt.startswith(bos_token)
    prompt_ids = _encode_text(tokenizer, prompt, add_special_tokens=add_special)
    if not prompt_ids:
        raise ValueError("Encoded prompt is empty")

    eos_ids = _get_eos_token_ids(tokenizer)
    cache = make_prompt_cache(model)

    t_prefill_start = time.perf_counter()
    pos = 0
    logits = None
    while pos < len(prompt_ids):
        chunk = prompt_ids[pos : pos + prefill_step_size]
        x = mx.array([chunk], dtype=mx.int32)
        logits = model(x, cache=cache)
        pos += len(chunk)
        if pos < len(prompt_ids):
            mx.eval(logits)

    assert logits is not None
    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(next_tok)
    prefill_s = time.perf_counter() - t_prefill_start

    generated_ids: list[int] = []
    t_decode_start = time.perf_counter()
    first_id = int(next_tok.item())
    if max_tokens > 0 and first_id not in eos_ids:
        generated_ids.append(first_id)
        for _ in range(max_tokens - 1):
            step_logits = model(next_tok[:, None], cache=cache)
            next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
            mx.eval(next_tok)
            tok_id = int(next_tok.item())
            if tok_id in eos_ids:
                break
            generated_ids.append(tok_id)
    decode_s = time.perf_counter() - t_decode_start

    del cache, logits
    mx.clear_cache()

    text = _decode_tokens(tokenizer, generated_ids)
    timing = {
        "prompt_tokens": float(len(prompt_ids)),
        "generated_tokens": float(len(generated_ids)),
        "prefill_s": prefill_s,
        "decode_s": decode_s,
    }
    return text, generated_ids, timing


def run_fictional_icl(
    model: Any,
    tokenizer: Any,
    max_tokens: int = 160,
    case_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the multi-passage Fictional In-Context Learning (ICL) Blind Test gate.

    Returns overall metrics alongside separate ``dev`` and ``holdout`` split
    aggregates so tuning cases and unseen holdout cases are tracked cleanly.
    """
    t0 = time.perf_counter()
    if case_ids is not None:
        wanted = set(case_ids)
        selected_cases = [c for c in FICTIONAL_ICL_CASES if c["case_id"] in wanted]
    else:
        selected_cases = list(FICTIONAL_ICL_CASES)

    total_matched = 0
    total_facts = 0
    passed_questions = 0
    total_questions = 0
    loop_count = 0

    dev_matched = 0
    dev_total = 0
    dev_loops = 0
    holdout_matched = 0
    holdout_total = 0
    holdout_loops = 0

    case_results: list[dict[str, Any]] = []

    for case in selected_cases:
        split = str(case.get("split", "dev"))
        case_matched = 0
        case_facts = 0
        case_passed_q = 0
        case_loops = 0
        case_has_loop = False
        q_results: list[dict[str, Any]] = []

        for qa in case["questions"]:
            prompt = format_fictional_prompt(
                passage=case["passage"],
                question=qa["question"],
                tokenizer=tokenizer,
                language=case.get("language", "auto"),
            )
            raw_answer, gen_ids, _ = _greedy_generate(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
            )
            score = score_fictional_answer(raw_answer, qa["required_fact_groups"])
            rep = compute_repetition_metrics(score["cleaned_answer"], token_ids=gen_ids)

            case_matched += score["matched_facts"]
            case_facts += score["total_facts"]
            if score["exact_pass"]:
                case_passed_q += 1
            if rep["is_degenerate_loop"]:
                case_has_loop = True
                case_loops += 1
                loop_count += 1

            q_results.append(
                {
                    "question_id": qa["question_id"],
                    "question": qa["question"],
                    "raw_answer": raw_answer,
                    "cleaned_answer": score["cleaned_answer"],
                    "matched_facts": score["matched_facts"],
                    "total_facts": score["total_facts"],
                    "fact_recall": score["fact_recall"],
                    "exact_pass": score["exact_pass"],
                    "matched_groups": score["matched_groups"],
                    "missing_groups": score["missing_groups"],
                    "is_degenerate_loop": rep["is_degenerate_loop"],
                    "generated_tokens": len(gen_ids),
                }
            )

        num_q = len(case["questions"])
        total_matched += case_matched
        total_facts += case_facts
        passed_questions += case_passed_q
        total_questions += num_q

        if split == "holdout":
            holdout_matched += case_matched
            holdout_total += case_facts
            holdout_loops += case_loops
        else:
            dev_matched += case_matched
            dev_total += case_facts
            dev_loops += case_loops

        case_results.append(
            {
                "case_id": case["case_id"],
                "split": split,
                "domain": case["domain"],
                "language": case["language"],
                "matched_facts": case_matched,
                "total_facts": case_facts,
                "fact_recall": (case_matched / case_facts) if case_facts > 0 else 1.0,
                "passed_questions": case_passed_q,
                "num_questions": num_q,
                "has_loop": case_has_loop,
                "loop_count": case_loops,
                "questions": q_results,
            }
        )

    dev_fact_recall: float | None = (dev_matched / dev_total) if dev_total > 0 else None
    holdout_fact_recall: float | None = (
        (holdout_matched / holdout_total) if holdout_total > 0 else None
    )

    elapsed_s = time.perf_counter() - t0
    return {
        "num_cases": len(case_results),
        "num_questions": total_questions,
        "matched_facts": total_matched,
        "total_facts": total_facts,
        "overall_fact_recall": (total_matched / total_facts) if total_facts > 0 else 1.0,
        "passed_questions": passed_questions,
        "question_pass_rate": (passed_questions / total_questions) if total_questions > 0 else 1.0,
        "loop_count": loop_count,
        "dev_fact_recall": dev_fact_recall,
        "dev_matched_facts": dev_matched,
        "dev_total_facts": dev_total,
        "dev_loop_count": dev_loops,
        "holdout_fact_recall": holdout_fact_recall,
        "holdout_matched_facts": holdout_matched,
        "holdout_total_facts": holdout_total,
        "holdout_loop_count": holdout_loops,
        "elapsed_s": elapsed_s,
        "cases": case_results,
    }


def run_wikitext_ppl(
    model: Any,
    tokenizer: Any,
    data_path: str | Path | None = None,
    window_size: int = 512,
    stride: int = 512,
    max_tokens: int = 16384,
) -> dict[str, Any]:
    """Compute sliding-window perplexity on WikiText-2 in float32 cross-entropy.

    Rigorous default evaluates 16,384 tokens (32 windows of 512 tokens with
    stride 512).
    """
    import mlx.core as mx
    import mlx.nn as nn

    path = Path(data_path) if data_path is not None else DEFAULT_WIKITEXT_PATH
    if not path.exists():
        raise FileNotFoundError(f"WikiText-2 dataset not found at {path}")

    t0 = time.perf_counter()
    text = path.read_text(encoding="utf-8")
    tokens = _encode_text(tokenizer, text, add_special_tokens=False)
    if max_tokens is not None and len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]

    spans = compute_sliding_window_spans(len(tokens), window_size=window_size, stride=stride)
    if not spans:
        raise ValueError(f"Insufficient tokens ({len(tokens)}) to compute perplexity")

    total_nll = 0.0
    total_scored = 0

    for start, end, score_offset in spans:
        chunk = tokens[start:end]
        x = mx.array([chunk[:-1]], dtype=mx.int32)
        y = mx.array([chunk[1:]], dtype=mx.int32)

        logits = model(x)
        scored_logits = logits[:, score_offset:, :].astype(mx.float32)
        scored_y = y[:, score_offset:]

        loss = nn.losses.cross_entropy(scored_logits, scored_y, reduction="sum")
        mx.eval(loss)

        total_nll += float(loss.item())
        total_scored += int(scored_y.size)

        del logits, scored_logits, scored_y, loss, x, y
        mx.clear_cache()

    ppl = compute_ppl_from_nll(total_nll, total_scored)
    elapsed_s = time.perf_counter() - t0
    return {
        "ppl": ppl,
        "avg_nll": total_nll / total_scored,
        "total_nll": total_nll,
        "scored_tokens": total_scored,
        "input_tokens": len(tokens),
        "window_size": window_size,
        "stride": stride,
        "num_windows": len(spans),
        "data_path": str(path),
        "elapsed_s": elapsed_s,
    }


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def run_hellaswag(
    model: Any,
    tokenizer: Any,
    data_path: str | Path | None = None,
    offset: int = 100,
    num_samples: int = 500,
) -> dict[str, Any]:
    """Evaluate HellaSwag validation accuracy using length-normalized ending log-prob.

    Default ``offset=100, num_samples=500`` evaluates leak-free samples
    ``100..599``, strictly avoiding the 0-63 range previously touched by
    legacy 1D calibration scripts while reducing small-sample variance.
    """
    import mlx.core as mx
    import mlx.nn as nn

    path = Path(data_path) if data_path is not None else DEFAULT_HELLASWAG_PATH
    if not path.exists():
        raise FileNotFoundError(f"HellaSwag dataset not found at {path}")

    t0 = time.perf_counter()
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx < offset:
                continue
            if len(samples) >= num_samples:
                break
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    correct = 0
    total = 0

    for sample_idx, item in enumerate(samples):
        ctx = item["ctx"]
        endings = item["endings"]
        label = int(item["label"])

        ctx_tokens = _encode_text(tokenizer, ctx)
        scores: list[float] = []

        for ending in endings:
            full_tokens = _encode_text(tokenizer, f"{ctx} {ending}")
            if len(full_tokens) < 2:
                scores.append(-float("inf"))
                continue

            prefix_len = _common_prefix_len(ctx_tokens, full_tokens)
            # Ensure at least one context token before the first scored ending token
            # and at least one ending token scored.
            prefix_len = max(1, min(prefix_len, len(full_tokens) - 1))

            x = mx.array([full_tokens[:-1]], dtype=mx.int32)
            y = mx.array([full_tokens[1:]], dtype=mx.int32)

            logits = model(x)
            ending_logits = logits[:, prefix_len - 1 :, :].astype(mx.float32)
            ending_y = y[:, prefix_len - 1 :]

            mean_nll = nn.losses.cross_entropy(ending_logits, ending_y, reduction="mean")
            mx.eval(mean_nll)
            scores.append(-float(mean_nll.item()))

            del logits, ending_logits, ending_y, mean_nll, x, y

        pred = max(range(len(scores)), key=lambda i: scores[i])
        if pred == label:
            correct += 1
        total += 1

        if (sample_idx + 1) % 10 == 0:
            mx.clear_cache()

    mx.clear_cache()
    elapsed_s = time.perf_counter() - t0
    acc = (correct / total) if total > 0 else 0.0
    return {
        "accuracy": acc,
        "accuracy_pct": acc * 100.0,
        "correct": correct,
        "total": total,
        "offset": offset,
        "data_path": str(path),
        "elapsed_s": elapsed_s,
    }


def _select_balanced_questions(
    questions: list[dict[str, Any]],
    categories: Sequence[str],
    max_prompts: int,
) -> list[dict[str, Any]]:
    """Select up to ``max_prompts`` questions balanced round-robin across ``categories``."""
    buckets: dict[str, list[dict[str, Any]]] = {cat: [] for cat in categories}
    for q in questions:
        cat = q.get("category")
        if cat in buckets:
            buckets[cat].append(q)

    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < max_prompts:
        added_any = False
        for cat in categories:
            if idx < len(buckets[cat]):
                selected.append(buckets[cat][idx])
                added_any = True
                if len(selected) >= max_prompts:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def run_open_generation(
    model: Any,
    tokenizer: Any,
    data_path: str | Path | None = None,
    categories: tuple[str, ...] = ("writing", "reasoning"),
    max_prompts: int = 6,
    max_tokens: int = 200,
) -> dict[str, Any]:
    """Run open-ended MT-Bench generation and record diversity & loop collapse metrics."""
    path = Path(data_path) if data_path is not None else DEFAULT_QUESTIONS_PATH
    if not path.exists():
        raise FileNotFoundError(f"MT-Bench question file not found at {path}")

    t0 = time.perf_counter()
    all_questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_questions.append(json.loads(line))

    selected = _select_balanced_questions(all_questions, categories=categories, max_prompts=max_prompts)

    samples: list[dict[str, Any]] = []
    d2_vals: list[float] = []
    d3_vals: list[float] = []
    loop_count = 0
    total_gen_tokens = 0

    for item in selected:
        raw_prompt = item["turns"][0]
        formatted_prompt = apply_chat_template_safe(
            tokenizer,
            messages=[{"role": "user", "content": raw_prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        raw_output, gen_ids, timing = _greedy_generate(
            model=model,
            tokenizer=tokenizer,
            prompt=formatted_prompt,
            max_tokens=max_tokens,
        )
        cleaned_output = strip_thinking_block(raw_output)
        rep = compute_repetition_metrics(cleaned_output, token_ids=gen_ids)

        d2_vals.append(rep["distinct_2"])
        d3_vals.append(rep["distinct_3"])
        if rep["is_degenerate_loop"]:
            loop_count += 1
        total_gen_tokens += len(gen_ids)

        samples.append(
            {
                "question_id": item.get("question_id"),
                "category": item.get("category"),
                "prompt": raw_prompt,
                "raw_text": raw_output,
                "generated_text": cleaned_output,
                "generated_tokens": len(gen_ids),
                "decode_s": timing["decode_s"],
                "repetition_metrics": rep,
            }
        )

    num_prompts = len(samples)
    elapsed_s = time.perf_counter() - t0
    return {
        "num_prompts": num_prompts,
        "categories": list(categories),
        "mean_distinct_2": (sum(d2_vals) / num_prompts) if num_prompts > 0 else 0.0,
        "mean_distinct_3": (sum(d3_vals) / num_prompts) if num_prompts > 0 else 0.0,
        "degenerate_loop_count": loop_count,
        "degenerate_loop_rate": (loop_count / num_prompts) if num_prompts > 0 else 0.0,
        "avg_generated_tokens": (total_gen_tokens / num_prompts) if num_prompts > 0 else 0.0,
        "data_path": str(path),
        "elapsed_s": elapsed_s,
        "samples": samples,
    }


def _build_fixed_length_prompt_ids(tokenizer: Any, target_len: int) -> list[int]:
    seed_ids = _encode_text(tokenizer, _SYNTHETIC_SPEED_SEED_TEXT, add_special_tokens=False)
    if not seed_ids:
        seed_ids = [1, 2, 3, 4]
    eos_ids = _get_eos_token_ids(tokenizer)
    filtered = [tid for tid in seed_ids if tid not in eos_ids] or seed_ids
    repeats = (target_len // len(filtered)) + 1
    return (filtered * repeats)[:target_len]


def run_speed_and_memory(
    model: Any,
    tokenizer: Any,
    prefill_tokens: int = 512,
    decode_tokens: int = 128,
    kv_eval_seq_len: int = 2048,
    warmup_tokens: int = 8,
) -> dict[str, Any]:
    """Benchmark Prefill TTFT/throughput, Decode throughput, KV cache, and UMA memory."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    footprint = inspect_model_footprint(model)
    kv_bytes = estimate_kv_cache_bytes(
        layer_kv_heads=footprint["layer_kv_heads"],
        head_dim=footprint["head_dim"],
        seq_len=kv_eval_seq_len,
        dtype_bytes=2,
        batch_size=1,
    )

    prompt_ids = _build_fixed_length_prompt_ids(tokenizer, prefill_tokens)

    # Warmup Metal kernels / graph compilation
    warm_cache = make_prompt_cache(model)
    warm_prompt = mx.array([prompt_ids[: min(32, len(prompt_ids))]], dtype=mx.int32)
    warm_logits = model(warm_prompt, cache=warm_cache)
    warm_tok = mx.argmax(warm_logits[:, -1, :], axis=-1)
    mx.eval(warm_tok)
    for _ in range(max(0, warmup_tokens)):
        warm_logits = model(warm_tok[:, None], cache=warm_cache)
        warm_tok = mx.argmax(warm_logits[:, -1, :], axis=-1)
        mx.eval(warm_tok)
    del warm_cache, warm_logits, warm_tok, warm_prompt
    mx.clear_cache()
    mx.reset_peak_memory()

    # Timed Prefill
    cache = make_prompt_cache(model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    t_pre = time.perf_counter()
    logits = model(x, cache=cache)
    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(next_tok)
    prefill_ttft_s = max(time.perf_counter() - t_pre, 1e-9)
    prefill_tok_s = prefill_tokens / prefill_ttft_s

    # Timed Decode (fixed token budget, ignoring EOS for fair throughput measurement)
    t_dec = time.perf_counter()
    for _ in range(decode_tokens):
        step_logits = model(next_tok[:, None], cache=cache)
        next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
        mx.eval(next_tok)
    decode_elapsed_s = max(time.perf_counter() - t_dec, 1e-9)
    decode_tok_s = decode_tokens / decode_elapsed_s

    active_mem_gb = mx.get_active_memory() / (1024**3)
    peak_mem_gb = mx.get_peak_memory() / (1024**3)

    del cache, logits, next_tok, x
    mx.clear_cache()

    return {
        "logical_params": footprint["logical_params"],
        "weight_bytes": footprint["weight_bytes"],
        "weight_gb": footprint["weight_gb"],
        "num_layers": footprint["num_layers"],
        "head_dim": footprint["head_dim"],
        "layer_kv_heads": footprint["layer_kv_heads"],
        "layer_intermediate_sizes": footprint["layer_intermediate_sizes"],
        "is_quantized": footprint["is_quantized"],
        "quantization_bits": footprint["quantization_bits"],
        "active_mem_gb": active_mem_gb,
        "peak_mem_gb": peak_mem_gb,
        "kv_eval_seq_len": kv_eval_seq_len,
        "kv_cache_bytes_at_2k": kv_bytes,
        "kv_cache_mb_at_2k": kv_bytes / (1024**2),
        "prefill_tokens": prefill_tokens,
        "decode_tokens": decode_tokens,
        "prefill_ttft_s": prefill_ttft_s,
        "prefill_tok_s": prefill_tok_s,
        "decode_elapsed_s": decode_elapsed_s,
        "decode_tok_s": decode_tok_s,
    }
